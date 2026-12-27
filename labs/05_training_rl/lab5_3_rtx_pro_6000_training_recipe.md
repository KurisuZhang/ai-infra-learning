# Lab 5.3: NVIDIA RTX PRO 6000 (96GB Blackwell) & Colab T4 Training / GRPO Recipes

本手册提供可直接复制执行的现代大模型微调与 **GRPO 强化学习后训练** 工程配方，专门针对你的两套 GPU 环境量身定容：
- **Tier 3 主力机：NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7 ECC, SM120, 1792 GB/s, 原生 BF16/FP8/FP4)**
- **Tier 2 云端实验：Google Colab Free T4 (16GB, SM75, FP16) / Pro L4 (24GB, SM89, BF16/FP8)**

---

## 1. RTX PRO 6000 Blackwell (SM120) 环境准备 Checklist

Blackwell SM120 需要 **CUDA 12.8+** 与新版 PyTorch / Triton / vLLM：

```bash
# 1. 创建独立 GPU 环境
uv venv .venv-gpu --python 3.12 && source .venv-gpu/bin/activate

# 2. 安装支持 SM120 (CUDA 12.8) 的 PyTorch
uv pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. 安装现代微调与 RL 后训练生态
uv pip install transformers accelerate peft bitsandbytes trl datasets vllm
```

快速核验 Blackwell Tensor Core 与显存：
```bash
python -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, f'{p.total_memory/1024**3:.1f}GB', f'SM{p.major}{p.minor}', 'BF16:', torch.cuda.is_bf16_supported())"
```

---

## 2. 单卡 RTX PRO 6000 (96GB) 显存容量边界速查表

96GB 显存的核心红利在于：**过去在 80GB H100/A100 上捉襟见肘的 32B 推理强化学习或 70B QLoRA 微调，如今单卡即可丝滑跑通！**

| 任务场景 | 推荐基座模型 | 精度与优化策略 | 静态显存 (权重+优化器) | 激活 + KV Rollout | 总估算显存 | 96GB 余量 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **黄金 SFT / GRPO** | **Qwen2.5-7B / 14B** | **BF16 + LoRA (r=32)** + Act Ckpt + 共享 Ref | ~18–33 GB | ~26–30 GB | **~45–63 GB** | **33–51 GB** |
| **大尺寸推理 RL** | **Qwen2.5-32B / DeepSeek-R1-Distill-32B** | **QLoRA (NF4 + BF16 LoRA r=32)** + Act Ckpt | ~25.5 GB | ~32 GB | **~57.5 GB** | **~38.5 GB** |
| **超大规模单卡 SFT** | **Llama-3.3-70B / Qwen2.5-72B** | **QLoRA (NF4 + Double Quant)** + 8-bit Paged AdamW + Act Ckpt | ~44 GB | ~24 GB | **~68 GB** | **~28 GB** |
| **多卡全参 GRPO** | **Qwen2.5-14B (2x GPU)** | **PyTorch FSDP2 (`fully_shard`)** + 8-bit AdamW + Act Ckpt | ~58.8 GB/卡 | ~22 GB/卡 | **~80.8 GB/卡** | **~15 GB/卡** |

> [!TIP]
> **GRPO 省显存黄金技巧（Single-GPU 必看）**：
> 1. **零拷贝 Reference Model**：使用 LoRA 训练 Policy 时，计算 $\pi_{\text{ref}}$ 对数概率无需再加载一份 7B/32B 权重！直接调用 `with model.disable_adapter():` 即可复用同一份冻结基座权重，立省 15–65 GB 显存！
> 2. **vLLM Colocated Sleep Mode**：在 GRPO 采样 (Rollout) 与训练 (Update) 交替执行时，开启 vLLM `sleep(level=1)` 将推理 KV Cache 临时卸载到主机内存，避免 Rollout 引擎与训练框架争抢 96GB VRAM！

---

## 3. 可复现启动配方

### Recipe A: 单卡 RTX PRO 6000 (96GB) — Qwen2.5-7B BF16 LoRA GRPO (TRL + vLLM)

```bash
# 运行数学可验证奖励 GRPO (如 GSM8K / MATH)
trl grpo \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
  --dataset_name openai/gsm8k \
  --output_dir ./outputs/qwen25-7b-grpo-rtx6000 \
  --bf16 true \
  --use_peft true \
  --lora_r 32 \
  --lora_alpha 64 \
  --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
  --num_generations 8 \
  --max_prompt_length 1024 \
  --max_completion_length 2048 \
  --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 4 \
  --gradient_checkpointing true \
  --learning_rate 5e-6 \
  --beta 0.04 \
  --use_vllm true \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization 0.40 \
  --vllm_enable_sleep_mode true
```

### Recipe B: 单卡 RTX PRO 6000 (96GB) — Qwen2.5-32B QLoRA GRPO

```bash
trl grpo \
  --model_name_or_path Qwen/Qwen2.5-32B-Instruct \
  --dataset_name openai/gsm8k \
  --output_dir ./outputs/qwen25-32b-qlora-grpo-rtx6000 \
  --bf16 true \
  --load_in_4bit true \
  --bnb_4bit_quant_type nf4 \
  --bnb_4bit_use_double_quant true \
  --use_peft true \
  --lora_r 32 \
  --lora_alpha 64 \
  --optim paged_adamw_8bit \
  --num_generations 8 \
  --max_prompt_length 1024 \
  --max_completion_length 1536 \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 8 \
  --gradient_checkpointing true \
  --learning_rate 1e-5 \
  --beta 0.04
```

### Recipe C: PyTorch 原生 FSDP2 (`fully_shard`) 脚手架实测

```bash
# 查看所有硬件显存预算表:
python labs/05_training_rl/train_fsdp2_grpo_gpu.py --preset rtx_pro_6000_96gb_qlora_32b --dry-run

# 单卡/多卡实际运行 PyTorch FSDP2 GRPO step:
torchrun --nproc_per_node=1 labs/05_training_rl/train_fsdp2_grpo_gpu.py --preset rtx_pro_6000_96gb_bf16_7b
```

### Recipe D: ByteDance `verl` (HybridFlow) 单卡 96GB GRPO 关键超参参考

如果使用工业级 RL 框架 **`verl`** 在单卡 96GB 上跑 `Qwen2.5-7B-Instruct`：
```bash
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  actor_rollout_ref.model.path=Qwen/Qwen2.5-7B-Instruct \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.lora_rank=32 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.n=8 \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1
```

---

## 4. Google Colab Free T4 (16GB) 轻量化配方

> [!WARNING]
> **T4 (Turing, SM75) 避坑**：T4 **不支持原生 BF16** 和 FlashAttention-2！必须显式指定 `--fp16 true` 和 `--attn_implementation sdpa`。

```bash
# 在 Colab T4 上运行 1.5B 模型 QLoRA GRPO (~10.7 GB VRAM)
trl grpo \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --dataset_name openai/gsm8k \
  --output_dir ./outputs/qwen25-1.5b-grpo-t4 \
  --fp16 true \
  --load_in_4bit true \
  --bnb_4bit_quant_type nf4 \
  --use_peft true \
  --lora_r 16 \
  --lora_alpha 32 \
  --optim paged_adamw_8bit \
  --num_generations 4 \
  --max_prompt_length 512 \
  --max_completion_length 512 \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --gradient_checkpointing true
```
