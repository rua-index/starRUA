# Large-batch SFT throughput on eight GPUs

The first study compares large-batch recipes for Qwen3.5-9B. A [separate eight-GPU study](#scaling-to-a-moe-backbone) compares two FSDP2 recipes for Qwen4-35B-A3B. For the smaller baseline or the multi-node launch procedure, see the [two-GPU comparison](../README.md#two-gpu-throughput-on-libero-rollouts) and the [sequence-parallel guide](SEQUENCE_PARALLEL.md#run-sequence-parallel-sft-on-multiple-nodes).

## Experimental setting

- **Model and node.** Full-parameter SFT of Qwen3.5-9B on one eight-GPU H200 NVLink node. Each device reported 140.4 GiB of memory. The container had a 960 GiB host-memory limit. The runs used PyTorch 2.14.0, CUDA 13.0, Transformers 5.22.2 and Accelerate 1.15.0.
- **Workload.** All recipes read the same 512 distinct multi-turn LIBERO rollouts from raw JSONL, including 7,748 camera images. Each rollout contained 7,286–12,288 input tokens. One pass covered 5,307,838 input tokens and 2,722,978 supervised next tokens. Image tokens count toward input length. Selected assistant replies contribute to the loss.

## What we wanted to find

The target was a large **effective global batch** with useful supervised tokens per second and enough memory for a batch of near-limit trajectories. Global batch counts complete trajectories per optimizer update. It can grow by fitting more trajectories in a device microbatch, packing trajectories across a sequence-parallel group, or accumulating gradients over multiple microbatches. We compared the time each recipe took to process the same trajectories.

## Throughput on the same 512 trajectories

| Recipe | Global batch | Seconds/pass | Input tokens/s | Supervised tokens/s | Peak GPU GiB | Peak host GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerate DDP, 1 trajectory/GPU | 8 | 180.97 | 29,329 | 15,046 | 129.7 | 49.3 |
| Accelerate DDP, 1 trajectory/GPU × 8 accumulation steps | 64 | 156.81 | 33,849 | 17,365 | 137.1 | 54.6 |
| verl FSDP2, Ulysses SP2 | 64 | 266.03 | 19,952 | 10,236 | 63.9 | 540.0 |
| verl FSDP2, Ulysses SP2 | 128 | 261.49 | 20,299 | 10,413 | 101.2 | 919.5 |

**At the same global batch of 64**, DDP with eight accumulation steps delivered **17,365 supervised tokens/s**, 70% more than the 10,236 from verl SP2. DDP synchronized gradients once per eight local microbatches and used 137.1 GiB/GPU, leaving about 3.3 GiB. The sharded recipe used 63.9 GiB/GPU. For trajectories with this length distribution, DDP accumulation is the fastest measured option when device memory permits.

With verl, **batch 64** used four sequence-parallel groups of two GPUs. Each group packed 16 trajectories per update. At **batch 128**, each group packed 32. Doubling the batch saved 4.54 seconds on the timed pass (1.74% more tokens/s) and increased peak host memory by 379.5 GiB. Batch 64 left 420 GiB of host headroom, compared with 40.5 GiB at batch 128. For this node and workload, batch 64 is the better starting point for the offloaded recipe. These are single timed passes. Model quality was outside the measurement. Host sampling for the DDP batch-8 run began after startup.

## What fits when trajectories approach the length limit?

The 12,288-token stress tests used trajectories of 11,830–12,288 tokens. DDP completed eight updates with one trajectory per GPU (global batch 8, 129.8 GiB/GPU). Two trajectories per GPU (global batch 16) exhausted GPU memory on the second update when cross-entropy requested another 22.66 GiB. DDP at global batch 64, with one trajectory per GPU and eight accumulation steps, completed two updates over the near-limit set. All eight ranks processed eight microbatches per update, including a 12,288-token trajectory, and peak device memory reached 137.4 GiB. With verl SP2, batch 32 and batch 128 each completed two updates. At batch 128, 256 distinct near-limit trajectories brought peak usage to 111.0 GiB/GPU.

At a 16,384-token limit, the SP comparison used the same 32 trajectories of 15,881–16,384 tokens. Each configuration repeated the same batch three times. The rates below use the last two updates.

| Global batch 32 | Parallel groups | Input tokens/s | Supervised tokens/s | Peak GPU GiB |
| --- | --- | ---: | ---: | ---: |
| FSDP2 across 8 GPUs, SP2 | 4 groups of 2 GPUs | 18,771 | 9,246 | 53.6 |
| FSDP2 across 8 GPUs, SP4 | 2 groups of 4 GPUs | 17,150 | 8,447 | 54.6 |

SP2 was faster at this length and batch. DDP at global batch 8 also completed four updates on those 32 trajectories, reaching 138.3 GiB/GPU. That left about 2 GiB of device memory on this node. The longest production trajectory and the host-memory limit both affect which recipe fits.

## Running the measured recipes

StarRUA runs `verl` FSDP2 with FP32 parameter and AdamW shards, BF16 compute, FlashAttention 2, a chunked output head, sequence packing, and CPU offload for optimizer state and eligible saved activations. [Qwen3.5 verl recipe](../configs/sft_qwen35.yaml)

Run from the repository root. Export `MODEL_PATH` for the base model and `DATA_INDEX` for the raw rollout JSONL, with readable image paths. [Rollout format](../README.md#rollout-format) · [Backend installation](SEQUENCE_PARALLEL.md#launch-a-training-job)

```bash
mkdir -p results
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export RUN_DIR=$(mktemp -d "$PWD/results/starrua-sp2-XXXXXXXX")
DATA_FORMAT=rollout GPUS=8 SP_SIZE=2 BATCH=64 MAX_LENGTH=12288 STEPS=16 \
  bash starRUA/train/train_sequence_parallel.sh \
  data.max_token_len_per_gpu=98304 data.use_dynamic_bsz=true data.num_workers=0 \
  trainer.total_epochs=2 trainer.resume_mode=disable
```

The verl token budget is per GPU for a packed microbatch. Batch 64 needs room for 16 near-limit trajectories across each SP2 pair, giving `16 × 12,288 / 2 = 98,304` tokens per GPU. For batch 128, set `BATCH=128`, `STEPS=8` and `data.max_token_len_per_gpu=196608`. When measuring throughput with the public launchers, time the second pass through its last optimizer update. The launchers also save model outputs.

## Scaling to a MoE backbone

Qwen4-35B-A3B is the MoE example. The runs used one eight-GPU H200 NVLink node, with 140.4 GiB per GPU and a 960 GiB host-memory limit. Both recipes use BF16 model compute, FSDP2 across eight ranks and a global batch of eight complete trajectories, with one trajectory per GPU. The Qwen4 verl recipe runs at SP1. Use Qwen4 token and image caches for either recipe. [Model and data setup](QWEN4.md)

Expert routing limits the number of experts used per token. Training capacity still depends on the expert weights and optimizer state, the length of the trajectories, and large model-specific weights. Qwen4 uses an N-gram embedding table to add features derived from adjacent tokens. The table alone takes about 38 GiB in BF16. Its storage and communication depend on how the backend performs the lookup.

### Qwen4 verl FSDP2 configuration

StarRUA trains Qwen4-35B-A3B through [configs/sft_qwen4.yaml](../configs/sft_qwen4.yaml) and the [Qwen4 verl model adapter](../starRUA/train/verl/qwen4_model.py):

- **N-gram lookup**: Each rank temporarily all-gathers the table for forward lookup; the adapter skips the backward weight gather and excludes the N-gram layer from activation recomputation.
- **Parameter and optimizer placement**: [FSDP2 CPU offload](https://docs.pytorch.org/docs/2.14/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.CPUOffloadPolicy) places parameter and gradient shards on the host, and PyTorch fused AdamW updates FP32 weights and moments on the host.
- **Activation offload**: Trajectories longer than 32,768 tokens offload saved activations to host memory.

### Eight-GPU measurements

On the frozen LIBERO index of 4,640 rows (first eight updates, excluding full checkpoint writes), `verl` FSDP2 SP1 at global batch 8 ran at **1,934 input tokens/s** (**1,279 supervised tokens/s**, 624 s total). On a boundary batch containing the 152,644-token longest trajectory plus seven short ones (214,497 input tokens / 165,906 supervised tokens), one update completed in ~295 seconds across all eight ranks.

### How to scale the recipe

1. **Start with one full trajectory per GPU.** Run a single validation step on a small index with `trainer.total_training_steps=1` and `optim.lr_warmup_steps=0`. [Qwen4 launch instructions](QWEN4.md#train-with-verl-fsdp2)
2. **Measure a fixed batch order.** Include representative batches, the longest individual trajectory and a batch with several long trajectories. Measure input and supervised tokens per second after warm-up. Record the highest GPU memory across ranks and host memory after the optimizer state is allocated. Time checkpoint writes separately.
3. **Raise one limit at a time.** Increase the global batch only after the target length and a batch of long trajectories fit with memory headroom.
