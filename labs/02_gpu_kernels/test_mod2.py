"""Unit tests for Module 02: Online Softmax, Tiled FlashAttention-2 & GPU Kernel Scripts."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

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


lab2_1 = _load_local("lab2_1_online_softmax_flash_attn")
lab2_2 = _load_local("lab2_2_triton_fused_softmax_rmsnorm_gpu")
lab2_3 = _load_local("lab2_3_torch_compile_cuda_graph_gpu")


def test_online_softmax_numerical_accuracy_and_stability():
    seed_everything(10)
    # Include huge positive/negative magnitudes to test overflow protection
    x = torch.randn(5, 131) * 50.0 + 1000.0
    ref = F.softmax(x, dim=-1)
    out_3pass = lab2_1.safe_softmax_3pass(x)
    out_online = lab2_1.online_softmax_tiled(x, block_size=17)

    assert torch.isfinite(out_online).all()
    assert torch.allclose(out_3pass, ref, atol=1e-6)
    assert torch.allclose(out_online, ref, atol=1e-6)


@pytest.mark.parametrize("seq_len", [64, 137])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("tile_sizes", [(16, 16), (32, 16), (16, 32)])
def test_flash_attention_v2_matches_sdpa(seq_len: int, causal: bool, tile_sizes: tuple[int, int]):
    seed_everything(11)
    br, bc = tile_sizes
    q = torch.randn(2, 4, seq_len, 32)
    k = torch.randn(2, 4, seq_len, 32)
    v = torch.randn(2, 4, seq_len, 32)

    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    fa_out, stats = lab2_1.flash_attention_v2_tiled(q, k, v, block_r=br, block_c=bc, causal=causal)

    max_err = (fa_out - ref).abs().max().item()
    assert max_err < 1e-5, f"FlashAttention-2 error too high: {max_err}"
    assert stats.total_hbm_bytes > 0
    if causal:
        # Upper-triangular tile pruning should skip tiles when seq_len > tile size
        assert stats.tiles_skipped_causal > 0


def test_flash_attention_v2_io_reduction_scales_with_seq_len():
    seed_everything(12)
    ratios = []
    for n in (128, 512):
        q = torch.randn(1, 4, n, 64)
        k = torch.randn(1, 4, n, 64)
        v = torch.randn(1, 4, n, 64)
        _, std_io = lab2_1.standard_attention_with_io(q, k, v, causal=True, elem_bytes=2)
        _, fa_io = lab2_1.flash_attention_v2_tiled(q, k, v, block_r=64, block_c=64, causal=True, elem_bytes=2)
        ratios.append(std_io.total_hbm_bytes / fa_io.total_hbm_bytes)

    # At N=512, FlashAttention-2 must achieve substantial (>2x) HBM IO reduction and improve vs N=128
    assert ratios[1] > 2.0
    assert ratios[1] > ratios[0]


def test_gpu_kernel_scripts_ast_and_cpu_fallbacks():
    # 1. Verify strict Python syntax of GPU scripts
    mod_dir = Path(__file__).resolve().parent
    for fname in ("lab2_2_triton_fused_softmax_rmsnorm_gpu.py", "lab2_3_torch_compile_cuda_graph_gpu.py"):
        src = (mod_dir / fname).read_text(encoding="utf-8")
        ast.parse(src)

    # 2. Verify PyTorch fallback paths in lab2_2 run accurately on CPU
    rms_err, sm_err, fa_err = lab2_2.run_verification_and_benchmark(do_benchmark=False)
    assert rms_err < 1e-5
    assert sm_err < 1e-5
    assert fa_err < 1e-5

    # 3. Verify CPU smoke demo in lab2_3 runs cleanly
    smoke = lab2_3.run_cpu_smoke_demo(n_layers=2, d_model=64, d_ff=128)
    assert smoke["eager_cpu_ms"] > 0.0
