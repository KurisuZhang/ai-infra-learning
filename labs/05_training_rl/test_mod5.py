"""Unit tests for Module 05: LoRA/QLoRA, Activation Checkpointing, GRPO & FSDP2 Recipes."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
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


lab5_1 = _load_local("lab5_1_lora_qlora_and_ckpt")
lab5_2 = _load_local("lab5_2_grpo_rl_post_training")
lab5_3 = _load_local("train_fsdp2_grpo_gpu")


# ---------------------------------------------------------------------------
# Lab 5.1: LoRA, QLoRA NF4 & Activation Checkpointing Tests
# ---------------------------------------------------------------------------
def test_lora_zero_init_frozen_base_and_exact_merge():
    seed_everything(50)
    lora = lab5_1.LoRALinear(in_features=128, out_features=64, rank=8, alpha=16.0)
    x = torch.randn(4, 10, 128)

    # 1. At initialization, lora_B == 0 -> LoRA output equals base weight output exactly
    assert torch.allclose(lora(x), lora.base(x), atol=1e-6)
    assert not lora.base.weight.requires_grad
    assert lora.lora_A.requires_grad and lora.lora_B.requires_grad

    # 2. After training step, only lora_A & lora_B receive gradients
    loss = lora(x).pow(2).mean()
    loss.backward()
    assert lora.base.weight.grad is None
    assert lora.lora_B.grad is not None and lora.lora_B.grad.abs().sum() > 0

    # 3. Assign non-zero lora_B and verify merge_weights() & unmerge_weights() exact equivalence
    with torch.no_grad():
        lora.lora_B.normal_(std=0.1)
    y_unmerged = lora(x)
    lora.merge_weights()
    assert lora.merged
    y_merged = lora(x)
    assert torch.allclose(y_unmerged, y_merged, atol=1e-5)

    lora.unmerge_weights()
    assert not lora.merged
    y_restored = lora(x)
    assert torch.allclose(y_unmerged, y_restored, atol=1e-5)


def test_qlora_nf4_quantization_accuracy_and_compression():
    seed_everything(51)
    base = nn.Linear(256, 256, bias=False)
    idx, absmax, shape = lab5_1.nf4_quantize_blockwise(base.weight, block_size=64)
    w_rec = lab5_1.nf4_dequantize_blockwise(idx, absmax, shape)

    assert idx.max().item() <= 15 and idx.min().item() >= 0
    cos = F.cosine_similarity(base.weight.reshape(1, -1), w_rec.reshape(1, -1)).item()
    assert cos > 0.99, f"NF4 cosine similarity unexpectedly low: {cos}"

    qlora = lab5_1.QLoRALinear(base, rank=8, alpha=16.0, block_size=64)
    fp32_bytes = base.weight.numel() * 4.0
    assert fp32_bytes / qlora.storage_bytes_packed() > 5.0


def test_activation_checkpointing_exact_grads_and_memory_savings():
    res = lab5_1.measure_checkpointing_tradeoff(n_layers=6, batch_size=4, seq_len=32, d_model=64, d_ff=256)
    assert res["input_grad_max_diff"] < 1e-5
    assert res["param_grad_max_diff"] < 1e-5
    # Checkpointing saves substantial activation memory while recomputing forward blocks (2x calls)
    assert res["saved_act_bytes_ckpt"] < res["saved_act_bytes_std"]
    assert res["memory_reduction_ratio"] > 1.5
    assert res["fwd_calls_ckpt"] == 2 * res["fwd_calls_std"]


# ---------------------------------------------------------------------------
# Lab 5.2: DeepSeek GRPO Tests
# ---------------------------------------------------------------------------
def test_grpo_group_advantages_zero_mean_unit_std_and_degenerate_stability():
    # Standard mixed rewards across 3 prompts, group_size=4
    rewards = torch.tensor(
        [
            [1.0, 0.0, 0.5, 0.5],
            [2.0, 4.0, 6.0, 8.0],
            [1.0, 1.0, 1.0, 1.0],  # Degenerate zero-variance group!
        ],
        dtype=torch.float32,
    )
    adv = lab5_2.compute_group_advantages(rewards, eps=1e-8)
    assert torch.isfinite(adv).all()

    # Non-degenerate groups have mean == 0 and std == 1
    assert torch.allclose(adv[:2].mean(dim=-1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(adv[:2].std(dim=-1, unbiased=False), torch.ones(2), atol=1e-5)

    # Degenerate identical-reward group yields exact zeros (no NaN!)
    assert torch.allclose(adv[2], torch.zeros(4), atol=1e-7)


def test_schulman_kl_non_negative_and_zero_at_identity():
    logp = torch.linspace(-5.0, -0.1, 20)
    kl_zero = lab5_2.schulman_kl_divergence(logp, logp)
    assert torch.allclose(kl_zero, torch.zeros_like(logp), atol=1e-6)

    logp_shifted = logp + torch.randn_like(logp) * 0.5
    kl_pos = lab5_2.schulman_kl_divergence(logp_shifted, logp)
    assert (kl_pos >= -1e-7).all()
    assert kl_pos.mean().item() > 0.0


def test_grpo_clipped_objective_and_gradient_flow():
    # Positive advantage with huge policy ratio (> 1 + clip_eps) must be clipped!
    logp_old = torch.full((2, 4), -1.0)
    logp_ref = torch.full((2, 4), -1.0)
    # exp(0.5) ≈ 1.6487 > 1.2 -> strictly clipped when advantage > 0
    logp_new = (logp_old + 0.5).clone().requires_grad_(True)
    adv = torch.tensor([1.0, 1.0])
    mask = torch.ones((2, 4))

    loss, metrics = lab5_2.grpo_loss(logp_new, logp_old, logp_ref, adv, mask, clip_eps=0.2, beta_kl=0.0)
    # When beta=0 and ratio > 1.2 with A=+1, objective is clipped at exactly 1.2 -> loss = -1.2
    assert metrics["policy_obj"] == pytest.approx(1.2, abs=1e-5)
    assert loss.item() == pytest.approx(-1.2, abs=1e-5)
    assert metrics["clip_fraction"] == pytest.approx(1.0, abs=1e-5)

    # With KL enabled, gradient flows cleanly and stays finite
    logp_new2 = (logp_old + 0.05).clone().requires_grad_(True)
    loss2, _ = lab5_2.grpo_loss(logp_new2, logp_old, logp_ref, adv, mask, clip_eps=0.2, beta_kl=0.04)
    loss2.backward()
    assert logp_new2.grad is not None and torch.isfinite(logp_new2.grad).all()
    assert logp_new2.grad.abs().sum().item() > 0.0


def test_grpo_end_to_end_toy_training_improves_reward():
    summary = lab5_2.run_grpo_toy_training(steps=25, batch_prompts=8, group_size=8, inner_epochs=2, seed=42)
    assert summary.final_reward > summary.initial_reward + 0.15
    assert summary.final_kl >= 0.0
    assert summary.max_clip_fraction > 0.0


# ---------------------------------------------------------------------------
# Lab 5.3: RTX PRO 6000 FSDP2 / QLoRA / GRPO Script & Presets Tests
# ---------------------------------------------------------------------------
def test_fsdp2_grpo_script_presets_and_cpu_smoke():
    src = (Path(__file__).resolve().parent / "train_fsdp2_grpo_gpu.py").read_text(encoding="utf-8")
    ast.parse(src)

    # All provided presets must fit within their target hardware VRAM
    for name, recipe in lab5_3.TRAINING_RECIPES.items():
        assert recipe.fits_vram, f"Recipe {name} exceeds target VRAM ({recipe.est_total_gb_per_gpu} > {recipe.gpu_vram_gb})"

    metrics = lab5_3.run_smoke_training_step(preset="cpu_smoke", use_fsdp2=False)
    assert metrics["mean_kl"] >= 0.0
    assert torch.isfinite(torch.tensor(metrics["loss"]))
