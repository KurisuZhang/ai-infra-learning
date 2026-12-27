"""Unit tests for Module 01: Roofline Quantitative Analysis & Modern Transformer Blocks."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.hardware_specs import get_gpu_spec, get_model_spec
from common.utils import seed_everything

# 动态加载同目录模块，避免数字开头的包名导致导入问题
def _load_local(module_name: str):
    path = Path(__file__).resolve().parent / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


lab1_1 = _load_local("lab1_1_roofline_calculator")
lab1_2 = _load_local("lab1_2_modern_transformer_blocks")


# ---------------------------------------------------------------------------
# Lab 1.1: Roofline & Quantitative Analysis Tests
# ---------------------------------------------------------------------------
def test_gpu_ridge_points_and_critical_batch_size():
    h100 = get_gpu_spec("h100_sxm")
    rtx6000 = get_gpu_spec("rtx_pro_6000")

    # H100 BF16: 989 TFLOPS / 3350 GB/s * 1000 ≈ 295.22 FLOPs/Byte
    assert h100.ridge_point("bf16") == pytest.approx(989000.0 / 3350.0, rel=1e-4)
    # RTX PRO 6000 Blackwell BF16: 500 TFLOPS / 1792 GB/s * 1000 ≈ 279.02
    assert rtx6000.ridge_point("bf16") == pytest.approx(500000.0 / 1792.0, rel=1e-4)
    # RTX PRO 6000 FP8 compute is 2x BF16, so FP8 ridge point is 2x BF16
    assert rtx6000.ridge_point("fp8") == pytest.approx(2.0 * rtx6000.ridge_point("bf16"), rel=1e-4)

    # W4A16 (0.5B weights, BF16 compute) cuts critical batch size by 4x vs BF16
    b_bf16 = lab1_1.critical_batch_size_decode(rtx6000, "bf16")
    b_w4 = lab1_1.critical_batch_size_decode(rtx6000, "w4a16")
    assert b_w4 == pytest.approx(b_bf16 / 4.0, rel=1e-4)


def test_rtx_pro_6000_96gb_vram_fit_llama3_70b():
    llama70b = get_model_spec("llama3_70b")
    rtx6000 = get_gpu_spec("rtx_pro_6000")

    # BF16 (~141GB weights) cannot fit on 96GB single GPU
    budget_bf16 = lab1_1.estimate_vram_budget(llama70b, rtx6000, precision="bf16", batch_size=1, total_seq_len=4096)
    assert not budget_bf16.fits

    # FP8 (~70.6GB weights) and W4A16 (~35.3GB weights) fit cleanly on RTX PRO 6000 96GB!
    budget_fp8 = lab1_1.estimate_vram_budget(llama70b, rtx6000, precision="fp8", kv_precision="fp8", batch_size=1, total_seq_len=4096)
    budget_w4 = lab1_1.estimate_vram_budget(llama70b, rtx6000, precision="w4a16", kv_precision="bf16", batch_size=1, total_seq_len=4096)
    assert budget_fp8.fits
    assert budget_w4.fits
    assert budget_w4.headroom_gb > budget_fp8.headroom_gb


def test_prefill_compute_bound_vs_decode_memory_bound():
    llama8b = get_model_spec("llama3_8b")
    rtx6000 = get_gpu_spec("rtx_pro_6000")

    pre = lab1_1.analyze_prefill(llama8b, rtx6000, prompt_len=2048, batch_size=1, precision="bf16")
    dec_b1 = lab1_1.analyze_decode(llama8b, rtx6000, context_len=2048, batch_size=1, precision="bf16")
    dec_b512 = lab1_1.analyze_decode(llama8b, rtx6000, context_len=512, batch_size=512, precision="bf16")

    assert pre.bottleneck == "Compute-Bound"
    assert dec_b1.bottleneck == "Memory-Bound"
    assert dec_b1.arithmetic_intensity < 5.0
    # Large decode batch moves toward / past compute bound and multiplies throughput dramatically
    assert dec_b512.arithmetic_intensity > dec_b1.arithmetic_intensity * 20
    assert dec_b512.throughput_tok_s > dec_b1.throughput_tok_s * 50


def test_deepseek_v3_moe_and_mla_kv_advantage():
    ds = get_model_spec("deepseek_v3")
    # DeepSeek-V3 ~671B total, ~37B active
    assert 600e9 < ds.total_params < 720e9
    assert 30e9 < ds.active_params < 45e9
    # MLA KV cache compression vs equivalent 128-head MHA must exceed 50x!
    stats = lab1_2.compare_kv_cache_compression()
    assert stats["mla_vs_mha_compression"] > 50.0
    assert stats["mla_vs_gqa_compression"] > 3.0


# ---------------------------------------------------------------------------
# Lab 1.2: Modern Transformer Building Blocks Tests
# ---------------------------------------------------------------------------
def test_rmsnorm_matches_pytorch_native():
    seed_everything(0)
    x = torch.randn(3, 10, 128)
    layer = lab1_2.RMSNorm(128, eps=1e-6)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(128))
    out = layer(x)
    ref = F.rms_norm(x, (128,), layer.weight, layer.eps)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)


def test_swiglu_shape_and_grad_flow():
    seed_everything(1)
    ffn = lab1_2.SwiGLU(d_model=64, d_ff=176)
    x = torch.randn(2, 8, 64, requires_grad=True)
    y = ffn(x)
    assert y.shape == (2, 8, 64)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_rope_relative_position_and_norm_preservation():
    seed_everything(2)
    rope = lab1_2.RotaryEmbedding(head_dim=64, max_seq_len=256)
    q = torch.randn(2, 4, 1, 64)
    k = torch.randn(2, 4, 1, 64)

    # 1. Orthogonality / L2 norm preservation
    c0, s0 = rope.get_cos_sin(1, start_pos=13)
    q_rot = lab1_2.apply_rotary_pos_emb(q, c0, s0)
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)

    # 2. Relative position property: <R_m q, R_n k> == <R_{m+d} q, R_{n+d} k>
    m, n, shift = 7, 29, 83
    cm, sm = rope.get_cos_sin(1, start_pos=m)
    cn, sn = rope.get_cos_sin(1, start_pos=n)
    dot_mn = (lab1_2.apply_rotary_pos_emb(q, cm, sm) * lab1_2.apply_rotary_pos_emb(k, cn, sn)).sum(dim=-1)

    cm2, sm2 = rope.get_cos_sin(1, start_pos=m + shift)
    cn2, sn2 = rope.get_cos_sin(1, start_pos=n + shift)
    dot_shifted = (lab1_2.apply_rotary_pos_emb(q, cm2, sm2) * lab1_2.apply_rotary_pos_emb(k, cn2, sn2)).sum(dim=-1)
    assert torch.allclose(dot_mn, dot_shifted, atol=1e-5)


def test_gqa_incremental_kv_cache_equivalence():
    seed_everything(3)
    gqa = lab1_2.GroupedQueryAttention(d_model=128, n_heads=8, n_kv_heads=2)
    x = torch.randn(2, 10, 128)

    full_out, full_cache = gqa(x, start_pos=0)
    # KV cache must only store n_kv_heads (2), not n_heads (8)
    assert full_cache[0].shape == (2, 2, 10, 16)
    assert full_cache[1].shape == (2, 2, 10, 16)

    # Prefill first 6 tokens, then decode 1 token at a time
    out_pre, cache = gqa(x[:, :6, :], start_pos=0)
    outs = [out_pre]
    for pos in range(6, 10):
        step_out, cache = gqa(x[:, pos : pos + 1, :], start_pos=pos, kv_cache=cache)
        outs.append(step_out)
    inc_out = torch.cat(outs, dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-5)


def test_mla_weight_absorption_and_kv_cache_equivalence():
    seed_everything(4)
    mla = lab1_2.MultiHeadLatentAttention(
        d_model=128,
        n_heads=8,
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_nope_head_dim=12,
        qk_rope_head_dim=4,
        v_head_dim=16,
    )
    x = torch.randn(2, 12, 128)

    # 1. Explicit decompression vs Weight Absorption exact mathematical equivalence
    out_explicit, cache_exp = mla(x, start_pos=0, use_absorption=False)
    out_absorbed, cache_abs = mla(x, start_pos=0, use_absorption=True)
    assert torch.allclose(out_explicit, out_absorbed, atol=1e-5)
    assert torch.allclose(cache_exp[0], cache_abs[0], atol=1e-6)
    assert torch.allclose(cache_exp[1], cache_abs[1], atol=1e-6)

    # 2. Verify compressed KV cache shape: only (kv_lora_rank) + (1 * qk_rope_head_dim), independent of n_heads!
    assert cache_exp[0].shape == (2, 12, 32)
    assert cache_exp[1].shape == (2, 1, 12, 4)
    assert mla.kv_cache_elems_per_token() == 36

    # 3. Incremental decode with Weight Absorption matches full Prefill
    out_pre, cache = mla(x[:, :7, :], start_pos=0, use_absorption=False)
    outs = [out_pre]
    for pos in range(7, 12):
        step_out, cache = mla(x[:, pos : pos + 1, :], start_pos=pos, kv_cache=cache, use_absorption=True)
        outs.append(step_out)
    inc_out = torch.cat(outs, dim=1)
    assert torch.allclose(out_explicit, inc_out, atol=1e-5)


def test_modern_transformer_block_both_modes():
    seed_everything(5)
    x = torch.randn(2, 8, 128)
    for mode in ("gqa", "mla"):
        blk = lab1_2.ModernTransformerBlock(d_model=128, n_heads=8, d_ff=320, attn_type=mode)
        out, _ = blk(x)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()
