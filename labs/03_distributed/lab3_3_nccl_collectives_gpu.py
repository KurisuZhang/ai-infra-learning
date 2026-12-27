#!/usr/bin/env python3
"""
Lab 3.3: Real torch.distributed Collective Communication Benchmark (Tier 3 Multi-GPU / Local Gloo)
==================================================================================================
使用原生 `torch.distributed` 实测四大分布式大模型核心集合通信算子的吞吐带宽：
1. **AllReduce**     (DDP / Megatron-TP 标配)      -> busbw = 2 * (N-1)/N * algbw
2. **AllGather**     (FSDP / ZeRO-3 / SP 标配)     -> busbw = (N-1)/N * algbw
3. **ReduceScatter** (FSDP / ZeRO-2 / SP 标配)     -> busbw = (N-1)/N * algbw
4. **AllToAll**      (DeepSeek MoE Expert Parallel)-> busbw = (N-1)/N * algbw

说明：
- **algbw** (Algorithm Bandwidth) = Message_Size_Bytes / Latency_Seconds
- **busbw** (Bus Bandwidth, NCCL Tests 行业标准指标) 将算法带宽换算为底层硬件链路 (NVLink / PCIe / IB)
  的实际有效带宽，方便直接与硬件峰值对比！

运行方式:
    # 1) 本地 Mac / 单机 CPU 一键多进程测试 (自动绑定 127.0.0.1 / lo0，避开 macOS VPN 网卡陷阱):
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python \
        labs/03_distributed/lab3_3_nccl_collectives_gpu.py --local-mp 2 --sizes-mb 0.5 2 --iters 5

    # 2) 本地 torchrun (Gloo 后端):
    GLOO_SOCKET_IFNAME=lo0 /Users/lin/Desktop/ai-infra/labs/.venv/bin/torchrun \
        --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29501 \
        labs/03_distributed/lab3_3_nccl_collectives_gpu.py --backend gloo --sizes-mb 1 4

    # 3) 多卡 GPU 服务器 (NCCL 后端, 例如多卡 RTX PRO 6000 / H100):
    torchrun --nproc_per_node=4 \
        labs/03_distributed/lab3_3_nccl_collectives_gpu.py --backend nccl --sizes-mb 4 16 64 256
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import print_table


def compute_busbw_gb_s(collective: str, total_bytes: int, latency_s: float, world_size: int) -> Tuple[float, float]:
    """按 NVIDIA nccl-tests 标准公式计算 (algbw_gb_s, busbw_gb_s).

    - AllReduce:     busbw = algbw * 2 * (N - 1) / N
    - AllGather:     busbw = algbw * (N - 1) / N
    - ReduceScatter: busbw = algbw * (N - 1) / N
    - AllToAll:      busbw = algbw * (N - 1) / N
    """
    if latency_s <= 0 or world_size < 1:
        raise ValueError("latency_s must be > 0 and world_size >= 1")
    algbw = (total_bytes / latency_s) / 1e9
    if world_size == 1:
        return algbw, 0.0
    factor = (world_size - 1) / world_size
    op = collective.lower()
    if op == "all_reduce":
        return algbw, algbw * 2.0 * factor
    if op in ("all_gather", "reduce_scatter", "all_to_all"):
        return algbw, algbw * factor
    raise ValueError(f"Unknown collective: {collective}")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_collective(
    op: str,
    size_mb: float,
    device: torch.device,
    world_size: int,
    warmup: int = 5,
    iters: int = 20,
) -> Tuple[float, float, float]:
    """在当前分布式进程组中实测单个集合通信算子，返回 (avg_ms, algbw_gb_s, busbw_gb_s)."""
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    elem_bytes = torch.tensor([], dtype=dtype).element_size()

    # 确保总元素数能被 world_size 整除
    total_elems = max(world_size, int((size_mb * 1024 * 1024) // elem_bytes))
    total_elems = (total_elems // world_size) * world_size
    shard_elems = total_elems // world_size
    actual_bytes = total_elems * elem_bytes

    if op == "all_reduce":
        buf = torch.ones(total_elems, dtype=dtype, device=device)

        def run_fn() -> None:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)

    elif op == "all_gather":
        inp = torch.ones(shard_elems, dtype=dtype, device=device)
        out = torch.empty(total_elems, dtype=dtype, device=device)

        def run_fn() -> None:
            dist.all_gather_into_tensor(out, inp)

    elif op == "reduce_scatter":
        inp = torch.ones(total_elems, dtype=dtype, device=device)
        out = torch.empty(shard_elems, dtype=dtype, device=device)

        def run_fn() -> None:
            if device.type == "cuda":
                dist.reduce_scatter_tensor(out, inp, op=dist.ReduceOp.SUM)
            else:
                # Gloo 后端对 reduce_scatter_tensor 支持有限，使用列表版 reduce_scatter
                inp_list = list(inp.chunk(world_size))
                dist.reduce_scatter(out, inp_list, op=dist.ReduceOp.SUM)

    elif op == "all_to_all":
        inp = torch.ones(total_elems, dtype=dtype, device=device)
        out = torch.empty(total_elems, dtype=dtype, device=device)

        if device.type == "cuda":
            def run_fn() -> None:
                dist.all_to_all_single(out, inp)
        else:
            # Gloo 后端在部分平台未内置 all_to_all_single，使用标准 P2P batch_isend_irecv 模拟 AllToAll
            rank = dist.get_rank()
            send_chunks = list(inp.chunk(world_size))
            recv_chunks = list(out.chunk(world_size))

            def run_fn() -> None:
                ops_p2p = []
                for peer in range(world_size):
                    if peer == rank:
                        recv_chunks[peer].copy_(send_chunks[peer])
                    else:
                        ops_p2p.append(dist.P2POp(dist.isend, send_chunks[peer], peer))
                        ops_p2p.append(dist.P2POp(dist.irecv, recv_chunks[peer], peer))
                if ops_p2p:
                    for req in dist.batch_isend_irecv(ops_p2p):
                        req.wait()

    else:
        raise ValueError(f"Unsupported op: {op}")

    for _ in range(warmup):
        run_fn()
    _sync(device)
    dist.barrier()

    t0 = time.perf_counter()
    for _ in range(iters):
        run_fn()
    _sync(device)
    dist.barrier()
    avg_s = (time.perf_counter() - t0) / iters

    algbw, busbw = compute_busbw_gb_s(op, actual_bytes, avg_s, world_size)
    return avg_s * 1e3, algbw, busbw


def _run_worker(rank: int, world_size: int, backend: str, sizes_mb: List[float], iters: int, from_spawn: bool) -> None:
    if from_spawn:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29517")
        if backend == "gloo" and platform.system() == "Darwin":
            os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        local_rank = rank
    else:
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    ops: List[str] = ["all_reduce", "all_gather", "reduce_scatter", "all_to_all"]
    rows = []
    for op in ops:
        for sz in sizes_mb:
            avg_ms, algbw, busbw = benchmark_collective(op, sz, device, world_size, iters=iters)
            rows.append([op, f"{sz:.1f} MB", f"{avg_ms:.3f} ms", f"{algbw:.2f} GB/s", f"{busbw:.2f} GB/s"])

    if rank == 0:
        print_table(
            headers=["Collective", "Msg Size", "Avg Latency", "AlgBW", "BusBW (NCCL Std)"],
            rows=rows,
            title=f"Lab 3.3 Collective Benchmark (backend={backend}, world_size={world_size}, device={device})",
        )

    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3.3: NCCL / Gloo Collective Bandwidth Benchmark")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "nccl", "gloo"])
    parser.add_argument("--sizes-mb", type=float, nargs="+", default=[1.0, 8.0, 32.0])
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--local-mp",
        type=int,
        default=0,
        help="Spawn N local processes via torch.multiprocessing (convenient for Mac CPU Gloo test)",
    )
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        backend = "nccl" if (torch.cuda.is_available() and args.local_mp == 0) else "gloo"

    if args.local_mp > 0:
        mp.spawn(
            _run_worker,
            args=(args.local_mp, backend, args.sizes_mb, args.iters, True),
            nprocs=args.local_mp,
            join=True,
        )
        return

    if "RANK" not in os.environ:
        print("Error: Launch via `torchrun` or `--local-mp 2`, e.g.:")
        print("  python labs/03_distributed/lab3_3_nccl_collectives_gpu.py --local-mp 2 --sizes-mb 0.5 2")
        print("  torchrun --nproc_per_node=4 labs/03_distributed/lab3_3_nccl_collectives_gpu.py --backend nccl")
        sys.exit(1)

    _run_worker(0, 1, backend, args.sizes_mb, args.iters, from_spawn=False)


if __name__ == "__main__":
    main()
