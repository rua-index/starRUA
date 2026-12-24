# Qwen4 RUA SFT

The Qwen4-35B-A3B MoE recipe runs on StarRUA's unified `verl` FSDP2 backend. It consumes cached rollouts through `VerlRolloutDataset`, uses the [Qwen4 verl model adapter](../starRUA/train/verl/qwen4_model.py) for native multimodal positions and fused linear cross-entropy, and normalizes assistant-token loss across GPUs. [Training entry point](../starRUA/train/cli.py) · [Qwen4 recipe](../configs/sft_qwen4.yaml)

## Data

The LIBERO index contains 4,639 distinct successful trajectories from 30 tasks across Goal, Spatial and Object (45,590 turns, 91,180 images). Use a frozen Qwen4 token cache whose rows provide `uid`, `row_path`, `tokens_path`, `frames`, `base_tokens`, and `supervised_tokens` (or pre-expanded `tokens` and `loss_tokens`). [Shared cached rollout loader](../starRUA/data/cached_rollout.py)

## Train with verl FSDP2

Prepare a Qwen4-capable CUDA environment (PyTorch 2.14 / CUDA 13.0, Qwen4-capable Transformers, NeMo sparse FA4 attention, FlashAttention 4, FLA, Liger Kernel) and install the [StarRUA build of verl](../starRUA/train/verl/install.sh). Pass `--no-deps` when the environment already has the compatible Qwen4 Transformers build.

The recipe runs one full trajectory per rank with FSDP2 CPU offload. For trajectories longer than 32,768 tokens, saved activations move to host memory. Gradient checkpointing skips the decoder layer owning the N-gram table to avoid a second all-gather during backward.

```bash
export MODEL_PATH="$PWD/models/Qwen4-35B-A3B"
export DATA_INDEX="$PWD/data/libero-qwen4/train.jsonl"
export RUN_DIR="$PWD/results/starrua-qwen4-verl"
export PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_cached_size_mb:32,pinned_max_round_threshold_mb:4

torchrun --standalone --nproc-per-node=8 --module starRUA.train \
  --config_yaml configs/sft_qwen4.yaml
```

For a single-step validation run on a small index, append `trainer.total_training_steps=1 optim.lr_warmup_steps=0`. The recipe uses a global batch of eight and saves a verl checkpoint at each epoch boundary.
