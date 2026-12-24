# LIBERO-Plus (StarRUA)

Closed-loop StarRUA VLM evaluation on [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) across 7 perturbation categories (`background`, `robot`, `camera`, `language`, `noise`, `layout`, `light`).

## 1. Simulator setup

Install the upstream [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) fork into a dedicated Python environment (`PLUS_PYTHON`), configure `LIBERO_CONFIG_PATH`, and install ImageMagick + Wand (required by [libero_plus_noise.py](libero_plus_noise.py) for seeded 512px sensor noise):

```bash
pip install -r benchmarks/LIBERO-plus/requirements.txt
pip install wand scikit-image scipy opencv-python-headless pillow
```

## 2. Evaluate with a VLM service

Start vLLM or SGLang on the GPU host:

```bash
bash scripts/serve_vlm.sh vllm /path/to/checkpoint
```

Run LIBERO-Plus from the repository root:

```bash
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen3.5-9B

LIBERO_PYTHON="$PLUS_PYTHON" LIBERO_CONFIG_PATH="$PLUS_CONFIG" RUN=./results/libero_plus \
  bash starRUA/eval/robot/eval_robot_tasks.sh libero_plus \
  --suite libero_goal --category background --task-ids 0 --trial-ids 0 --sample --seed 7
```

[libero_plus.py](libero_plus.py) handles variant loading, camera-axis checks, and per-frame seeded noise; it shares the Panda OSC controller and JSON schema with [benchmarks/LIBERO/](../LIBERO/README.md).
