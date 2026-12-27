#!/usr/bin/env python3
"""
Lab 5.2: DeepSeek-R1 GRPO (Group Relative Policy Optimization) from Scratch (Tier 1 Mac / Tier 2 Colab)
=======================================================================================================
从零实现 2025-2026 后训练/推理强化学习的核心算法 **GRPO (Shao et al., DeepSeekMath / DeepSeek-R1)**：
1. **为什么 GRPO 取代了经典 PPO？**
   - PPO 需要维护与 Policy 同等规模的 Critic (Value Model) 及其优化器状态，占掉近一半 RL 训练显存；
   - GRPO 对每个 Prompt 采样一组 G 个回复 {o_1, ..., o_G}，利用可验证规则奖励 {r_1, ..., r_G}
     直接计算**组内相对优势 (Group Relative Advantage)**，彻底移除 Critic 模型！
2. **核心数学组件（全部手写并严格单测）**:
   - Group Relative Advantage: `A_i = (r_i - mean(r)) / (std(r) + eps)` (含全相等奖励零方差稳定保护)
   - Unbiased Non-Negative Schulman KL Estimator (DeepSeek-R1 标配):
     `D_KL(pi || pi_ref) = exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0`
   - Clipped Surrogate Objective + KL Penalty (支持多轮 inner epoch 更新激发 ratio clipping!)
3. **端到端可运行 Toy RL 训练循环**:
   - 训练一个轻量自回归语言策略学习可验证算术映射规则，实时观察 Reward 单调上升、KL 稳定受控！

运行方式:
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/05_training_rl/lab5_2_grpo_rl_post_training.py
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import print_table, seed_everything


# ---------------------------------------------------------------------------
# 1. Core GRPO Mathematical Primitives
# ---------------------------------------------------------------------------
def compute_group_advantages(
    rewards: torch.Tensor,
    eps: float = 1e-8,
    normalize_std: bool = True,
) -> torch.Tensor:
    """计算 GRPO 组内相对优势 (Group Relative Advantage).

    Args:
        rewards: 形状 [num_prompts, group_size] 的每条回复标量奖励。
        eps: 数值稳定项，防止同组奖励全部相同时除零产生 NaN。
        normalize_std: True 为标准 DeepSeek-R1 GRPO；False 为 Dr. GRPO（消除难度方差偏差）。

    Returns:
        advantages: 形状 [num_prompts, group_size]，每组均值为 0；
                    当 std > 0 且 normalize_std=True 时，每组标准差 ≈ 1。
    """
    if rewards.ndim != 2:
        raise ValueError(f"Expected rewards of shape [num_prompts, group_size], got {tuple(rewards.shape)}")
    mean = rewards.mean(dim=-1, keepdim=True)
    centered = rewards - mean
    if not normalize_std:
        return centered
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    # 若组内所有样本奖励完全一致 (std == 0)，centered == 0，结果严格为 0 且不产生 NaN
    return centered / (std + eps)


def schulman_kl_divergence(logp_policy: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """DeepSeek-R1 采用的 Schulman 无偏非负 KL 散度估计器 (k3 estimator).

    公式: D_KL(pi || pi_ref) ≈ (pi_ref / pi) - log(pi_ref / pi) - 1
                            = exp(logp_ref - logp_policy) - (logp_ref - logp_policy) - 1
    数学性质: 由于对任意实数 u 恒有 e^u - u - 1 >= 0（当且仅当 u=0 时取等号），
              该估计器在任意采样轨迹上严格非负且低方差！
    """
    log_ratio = (logp_ref - logp_policy).clamp(min=-20.0, max=20.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """计算完整的 GRPO 策略梯度损失 (Clipped Surrogate Objective + Schulman KL Penalty).

    Args:
        logp_new:      [N, T] 当前待更新策略 pi_theta 对回复 Token 的对数概率 (requires_grad=True)
        logp_old:      [N, T] 采样 rollout 时的旧策略 pi_theta_old 对数概率 (detached)
        logp_ref:      [N, T] 冻结参考模型 pi_ref 对数概率 (detached)
        advantages:    [N]    展平后的组内相对优势 A_i (同一条回复内的所有 token 共享标量 A_i)
        response_mask: [N, T] 有效回复 Token 掩码 (1.0 表示回复 token, 0.0 表示 prompt/padding)
        clip_eps:      重要性采样比值裁剪阈值 (默认 0.2 -> [0.8, 1.2])
        beta_kl:       KL 正则惩罚系数 (默认 0.04)
    """
    log_ratio = (logp_new - logp_old.detach()).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)  # rho_{i,t} = pi_theta / pi_old

    adv = advantages.detach().unsqueeze(-1)  # [N, 1] 广播到该回复的所有 token
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_obj = torch.minimum(surr1, surr2)

    kl_per_tok = schulman_kl_divergence(logp_new, logp_ref.detach())
    # GRPO 目标最大化 (pg_obj - beta * kl)，故损失取负号
    per_tok_loss = -(pg_obj - beta_kl * kl_per_tok)

    mask = response_mask.float()
    # 先对每条回复内有效 token 求平均 (1 / |o_i|)，再对整个 group batch 求平均
    seq_lens = mask.sum(dim=-1).clamp(min=1.0)
    seq_loss = (per_tok_loss * mask).sum(dim=-1) / seq_lens
    loss = seq_loss.mean()

    with torch.no_grad():
        total_toks = mask.sum().clamp(min=1.0)
        clipped = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float() * mask
        metrics = {
            "loss": loss.item(),
            "policy_obj": ((pg_obj * mask).sum() / total_toks).item(),
            "mean_kl": ((kl_per_tok * mask).sum() / total_toks).item(),
            "mean_ratio": ((ratio * mask).sum() / total_toks).item(),
            "clip_fraction": (clipped.sum() / total_toks).item(),
        }
    return loss, metrics


# ---------------------------------------------------------------------------
# 2. Lightweight Autoregressive Policy & Verifiable Reward Task for End-to-End GRPO
# ---------------------------------------------------------------------------
class TinyCausalPolicy(nn.Module):
    """极轻量自回归 Transformer/GRU 策略，用于在 Mac CPU 上秒级跑通真实 GRPO 强化学习闭环."""

    def __init__(self, vocab_size: int = 16, d_model: int = 48) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward_logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.emb(token_ids))
        return self.lm_head(h)

    def sequence_logprobs(self, prompt_ids: torch.Tensor, response_ids: torch.Tensor) -> torch.Tensor:
        """计算策略生成 response_ids 中每个 token 的条件对数概率 log pi(o_t | q, o_{<t})."""
        full = torch.cat([prompt_ids, response_ids], dim=1)  # [N, P + T]
        logits = self.forward_logits(full[:, :-1])           # 预测位置 1 .. P+T-1
        p_len = prompt_ids.shape[1]
        resp_logits = logits[:, p_len - 1 :, :]              # [N, T, V]
        log_probs = F.log_softmax(resp_logits, dim=-1)
        return log_probs.gather(dim=-1, index=response_ids.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def sample_group(
        self,
        prompt_ids: torch.Tensor,
        group_size: int = 8,
        resp_len: int = 3,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """对每个 Prompt 采样 G 条回复，返回 (expanded_prompts [B*G, P], responses [B*G, T])."""
        expanded = prompt_ids.repeat_interleave(group_size, dim=0)
        cur = expanded
        generated = []
        for _ in range(resp_len):
            logits = self.forward_logits(cur)[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            generated.append(next_tok)
            cur = torch.cat([cur, next_tok], dim=1)
        return expanded, torch.cat(generated, dim=1)


def verifiable_arithmetic_reward(prompts: torch.Tensor, responses: torch.Tensor, vocab_size: int = 8) -> torch.Tensor:
    """可验证规则奖励函数 (模拟 DeepSeek-R1 数学/代码 Verifier):
    规则: 给定 1-token prompt [a] (a in 0..vocab_size-1)，期望策略自回归生成等差递推序列：
      - token 0 == a                       (+0.4 分)
      - token 1 == (a + 1) % vocab_size    (+0.3 分)
      - token 2 == (a + 2) % vocab_size    (+0.3 分)
    完全正确得 1.0 分，随机策略期望仅 1/vocab_size = 0.125，可在 ~30 步 GRPO 内清晰观测策略收敛！
    """
    a = prompts[:, 0]
    t0 = a % vocab_size
    t1 = (a + 1) % vocab_size
    t2 = (a + 2) % vocab_size
    r = (
        0.4 * (responses[:, 0] == t0).float()
        + 0.3 * (responses[:, 1] == t1).float()
        + 0.3 * (responses[:, 2] == t2).float()
    )
    return r


@dataclass
class GRPOTrainingSummary:
    initial_reward: float
    final_reward: float
    final_kl: float
    max_clip_fraction: float
    steps: int


def run_grpo_toy_training(
    steps: int = 35,
    batch_prompts: int = 8,
    group_size: int = 8,
    inner_epochs: int = 3,
    lr: float = 5e-3,
    beta_kl: float = 0.02,
    seed: int = 42,
) -> GRPOTrainingSummary:
    """运行完整的从零 GRPO 强化学习训练闭环，验证 Reward 显著提升且梯度稳定."""
    seed_everything(seed)
    vocab_size = 8
    policy = TinyCausalPolicy(vocab_size=vocab_size, d_model=48)
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)

    # 覆盖全部 8 个 prompt 的确定性评估集
    eval_prompts = torch.arange(vocab_size, dtype=torch.long).unsqueeze(1)

    def _eval_reward() -> float:
        with torch.no_grad():
            ep, er = policy.sample_group(eval_prompts, group_size=8, resp_len=3, temperature=0.8)
            return verifiable_arithmetic_reward(ep, er, vocab_size=vocab_size).mean().item()

    init_r = _eval_reward()
    last_kl = 0.0
    max_clip = 0.0

    for _ in range(steps):
        # 覆盖全部 prompt（或按 batch_prompts 随机采样），确保每步组内均有高质量对比信号
        if batch_prompts == vocab_size:
            prompts = eval_prompts
        else:
            prompts = torch.randint(0, vocab_size, (batch_prompts, 1))
        # 1. Rollout: 用当前策略作为 pi_old 采样 G 条回复
        with torch.no_grad():
            exp_prompts, responses = policy.sample_group(prompts, group_size=group_size, resp_len=3)
            rewards = verifiable_arithmetic_reward(exp_prompts, responses, vocab_size=vocab_size)
            rewards_grouped = rewards.view(prompts.shape[0], group_size)
            advantages = compute_group_advantages(rewards_grouped).reshape(-1)
            logp_old = policy.sequence_logprobs(exp_prompts, responses)
            logp_ref = ref_policy.sequence_logprobs(exp_prompts, responses)
            resp_mask = torch.ones_like(responses, dtype=torch.float32)

        # 2. Policy Optimization: 多轮 inner epochs 更新 (第 2/3 轮 rho != 1，激活 PPO/GRPO clipping!)
        for _epoch in range(inner_epochs):
            logp_new = policy.sequence_logprobs(exp_prompts, responses)
            loss, metrics = grpo_loss(
                logp_new=logp_new,
                logp_old=logp_old,
                logp_ref=logp_ref,
                advantages=advantages,
                response_mask=resp_mask,
                clip_eps=0.2,
                beta_kl=beta_kl,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            last_kl = metrics["mean_kl"]
            max_clip = max(max_clip, metrics["clip_fraction"])

    final_r = _eval_reward()
    return GRPOTrainingSummary(
        initial_reward=init_r,
        final_reward=final_r,
        final_kl=last_kl,
        max_clip_fraction=max_clip,
        steps=steps,
    )


def print_ppo_vs_grpo_vram_table(model_params_b: float = 7.0) -> None:
    """定量对比 7B 模型全参数 BF16 训练下 PPO vs GRPO 的静态显存占用 (RTX PRO 6000 96GB 视角)."""
    # Full BF16 trainable model = 16 bytes/param (2B param + 2B grad + 12B FP32 Adam)
    # Frozen inference-only model (Ref / RM) = 2 bytes/param
    policy_gb = model_params_b * 16.0
    ref_gb = model_params_b * 2.0
    critic_gb = model_params_b * 16.0
    rm_gb = model_params_b * 2.0

    ppo_total = policy_gb + critic_gb + ref_gb + rm_gb
    grpo_total = policy_gb + ref_gb  # 无 Critic + 规则可验证奖励无独立 Neural RM!
    print_table(
        headers=["RL Algorithm (7B Full BF16)", "Policy (16B/p)", "Critic (16B/p)", "Ref Model", "Reward Model", "Static VRAM Total"],
        rows=[
            ["Classic PPO (4 models)", f"{policy_gb:.0f} GB", f"{critic_gb:.0f} GB", f"{ref_gb:.0f} GB", f"{rm_gb:.0f} GB", f"{ppo_total:.0f} GB (OOM on 96GB!)"],
            ["DeepSeek GRPO (Rule Verifier)", f"{policy_gb:.0f} GB", "0 GB (Eliminated!)", f"{ref_gb:.0f} GB", "0 GB (Rule)", f"{grpo_total:.0f} GB (Fits 96GB w/ LoRA/FSDP/Offload)"],
        ],
        title="Why GRPO Revolutionized RL Post-Training Infrastructure (7B Reference)",
    )


def main() -> None:
    print("=== Lab 5.2: DeepSeek GRPO From-Scratch RL Post-Training ===")
    print_ppo_vs_grpo_vram_table(model_params_b=7.0)

    summary = run_grpo_toy_training(steps=35, batch_prompts=8, group_size=8, inner_epochs=2)
    print("\n--- Toy Verifiable Arithmetic GRPO Training Result ---")
    print(f"  Initial Mean Reward : {summary.initial_reward:.4f}")
    print(f"  Final Mean Reward   : {summary.final_reward:.4f} (+{summary.final_reward - summary.initial_reward:.4f})")
    print(f"  Final Mean KL       : {summary.final_kl:.4f}")
    print(f"  Max Clip Fraction   : {summary.max_clip_fraction:.4f}")


if __name__ == "__main__":
    main()
