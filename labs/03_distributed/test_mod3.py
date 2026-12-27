"""Unit tests for Module 03: Tensor/Sequence Parallelism, 1F1B Pipeline, ZeRO & NCCL."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import seed_everything


def _load_local(module_name: str):
    path = Path(__file__).resolve().parent / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


lab3_1 = _load_local("lab3_1_tensor_sequence_parallel_sim")
lab3_2 = _load_local("lab3_2_pipeline_1f1b_and_zero_sim")
lab3_3 = _load_local("lab3_3_nccl_collectives_gpu")


# ---------------------------------------------------------------------------
# Lab 3.1: Megatron TP & Sequence Parallelism Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tp_size", [2, 4])
def test_megatron_tp_mlp_forward_and_backward_equivalence(tp_size: int):
    seed_everything(20 + tp_size)
    d_model, d_ff = 64, 128
    x_ref = torch.randn(2, 12, d_model, requires_grad=True)
    x_tp = x_ref.detach().clone().requires_grad_(True)

    ref = lab3_1.SingleGPUSwiGLU(d_model, d_ff)
    tp = lab3_1.MegatronTPSwiGLU(d_model, d_ff, tp_size=tp_size)
    tp.load_from_single_gpu(ref)
    comm = lab3_1.SimulatedCommGroup(tp_size)

    y_ref = ref(x_ref)
    y_tp = tp(x_tp, comm=comm, sequence_parallel=False)
    assert torch.allclose(y_ref, y_tp, atol=1e-5)

    # Verify backward gradients on both inputs and sharded weights!
    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_tp.backward(grad_out)
    assert torch.allclose(x_ref.grad, x_tp.grad, atol=1e-5)

    tp_gate_grad = torch.cat([s.weight.grad for s in tp.w_gate.shards], dim=0)
    tp_down_grad = torch.cat([s.weight.grad for s in tp.w_down.shards], dim=1)
    assert torch.allclose(ref.w_gate.weight.grad, tp_gate_grad, atol=1e-5)
    assert torch.allclose(ref.w_down.weight.grad, tp_down_grad, atol=1e-5)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_megatron_tp_attention_equivalence(tp_size: int):
    seed_everything(30 + tp_size)
    x = torch.randn(2, 16, 64)
    ref = lab3_1.SingleGPUGQA(d_model=64, n_heads=8, n_kv_heads=4)
    tp = lab3_1.MegatronTPGQA(d_model=64, n_heads=8, n_kv_heads=4, tp_size=tp_size)
    tp.load_from_single_gpu(ref)
    comm = lab3_1.SimulatedCommGroup(tp_size)

    y_ref = ref(x)
    y_tp = tp(x, comm=comm, sequence_parallel=False)
    assert torch.allclose(y_ref, y_tp, atol=1e-5)


def test_sequence_parallelism_matches_comm_volume_and_cuts_activation_memory():
    res = lab3_1.compare_tp_vs_sp_block(
        batch_size=2, seq_len=32, d_model=128, n_heads=8, n_kv_heads=4, d_ff=256, tp_size=4
    )
    assert res["tp_max_diff"] < 1e-5
    assert res["sp_max_diff"] < 1e-5
    # Key SP theorem: AllGather + ReduceScatter == exact same communication bytes as AllReduce!
    assert res["sp_comm_bytes_per_rank"] == pytest.approx(res["tp_comm_bytes_per_rank"], rel=1e-6)
    # Non-TP activation memory (RMSNorm & Residual) cut strictly by 1 / tp_size (4x)
    assert res["sp_non_tp_act_bytes"] == pytest.approx(res["tp_non_tp_act_bytes"] / 4.0, rel=1e-6)


# ---------------------------------------------------------------------------
# Lab 3.2: 1F1B Pipeline & ZeRO-1/2/3 Tests
# ---------------------------------------------------------------------------
def test_pipeline_gpipe_vs_1f1b_bubble_and_activation_memory():
    p, m = 4, 12
    gpipe = lab3_2.simulate_gpipe(num_stages=p, num_microbatches=m, t_f=1, t_b=2)
    f1b = lab3_2.simulate_1f1b(num_stages=p, num_microbatches=m, t_f=1, t_b=2)

    expected_bubble = (p - 1) / (m + p - 1)
    assert gpipe.analytical_bubble_fraction == pytest.approx(expected_bubble, rel=1e-6)
    assert f1b.analytical_bubble_fraction == pytest.approx(expected_bubble, rel=1e-6)
    assert gpipe.bubble_fraction == pytest.approx(expected_bubble, abs=1e-6)
    assert f1b.bubble_fraction == pytest.approx(expected_bubble, abs=1e-6)

    # 1F1B keeps peak in-flight activations bounded to P (=4), whereas GPipe holds all M (=12)!
    assert gpipe.peak_inflight_activations == m
    assert f1b.peak_inflight_activations <= p
    assert f1b.peak_inflight_activations < gpipe.peak_inflight_activations

    # Interleaved 1F1B (v=2) reduces bubble fraction significantly
    inter = lab3_2.analyze_interleaved_1f1b(num_stages=p, num_microbatches=m, virtual_chunks=2)
    assert inter["interleaved_bubble"] < f1b.analytical_bubble_fraction
    assert inter["interleaved_bubble"] == pytest.approx((p - 1) / (2 * m + p - 1), rel=1e-6)


def test_zero_memory_formulas_and_real_pytorch_step_equivalence():
    # 1. Check 16*Psi mixed-precision analytical formulas
    psi = 1_000_000
    dp = 8
    reps = {r.stage: r for r in lab3_2.zero_memory_breakdown(psi, dp)}
    assert reps["DDP (ZeRO-0)"].total_bytes_per_gpu == pytest.approx(16 * psi)
    assert reps["ZeRO-1 (OS)"].total_bytes_per_gpu == pytest.approx(4 * psi + 12 * psi / dp)
    assert reps["ZeRO-2 (OS+G)"].total_bytes_per_gpu == pytest.approx(2 * psi + 14 * psi / dp)
    assert reps["ZeRO-3 / FSDP"].total_bytes_per_gpu == pytest.approx(16 * psi / dp)

    # 2. Check real PyTorch multi-step numerical equivalence & strict memory reduction
    ver = lab3_2.verify_zero_step_equivalence(dp_size=4, steps=3)
    for k in ("zero1", "zero2", "zero3"):
        assert ver[k]["max_diff"] < 1e-6, f"{k} diverged from DDP: {ver[k]['max_diff']}"
    assert ver["ddp"]["mem_bytes"] > ver["zero1"]["mem_bytes"] > ver["zero2"]["mem_bytes"] > ver["zero3"]["mem_bytes"]
    # ZeRO-3 must cut total stored state to 1/4 of DDP
    assert ver["zero3"]["mem_ratio"] == pytest.approx(0.25, rel=1e-5)


# ---------------------------------------------------------------------------
# Lab 3.3: NCCL / Gloo Collective Benchmark Script Tests
# ---------------------------------------------------------------------------
def test_nccl_benchmark_script_syntax_and_busbw_math():
    src = (Path(__file__).resolve().parent / "lab3_3_nccl_collectives_gpu.py").read_text(encoding="utf-8")
    ast.parse(src)

    # 1 GB message in 0.01s -> algbw = 100 GB/s across N=8 GPUs
    alg_ar, bus_ar = lab3_3.compute_busbw_gb_s("all_reduce", 1_000_000_000, 0.01, world_size=8)
    assert alg_ar == pytest.approx(100.0, rel=1e-5)
    assert bus_ar == pytest.approx(100.0 * 2.0 * 7 / 8, rel=1e-5)

    alg_ag, bus_ag = lab3_3.compute_busbw_gb_s("all_gather", 1_000_000_000, 0.01, world_size=8)
    assert bus_ag == pytest.approx(100.0 * 7 / 8, rel=1e-5)

    alg_a2a, bus_a2a = lab3_3.compute_busbw_gb_s("all_to_all", 1_000_000_000, 0.01, world_size=8)
    assert bus_a2a == pytest.approx(bus_ag, rel=1e-5)
