# MetaWorld MT50 (StarRUA)

Closed-loop StarRUA VLM evaluation on [MetaWorld MT50](https://github.com/Farama-Foundation/Metaworld) (50 manipulation tasks across `easy`, `medium`, `hard`, `very_hard`), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Simulator setup

```bash
pip install metaworld gymnasium mujoco numpy pillow
```

Set `MUJOCO_GL=egl` for headless Linux rendering.

## 2. Observation and action schema

- **Camera**: `corner2` (180°-rotated, 2/3 center crop)
- **State / Action JSON** (cm; Sawyer 4-DoF EEF position + gripper width in `[0.0, 8.0]` cm):

```json
{"arm": {"x": 0.0, "y": 0.0, "z": 0.0}, "gripper": {"width": 0.0}}
```

## 3. Evaluate with a VLM service

Start vLLM or SGLang on the GPU host:

```bash
bash scripts/serve_vlm.sh vllm /path/to/checkpoint
```

Run from the repository root:

```bash
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen3.5-9B

# Full or bucketed simulator evaluation
RUN=./results/metaworld bash starRUA/eval/robot/eval_robot_tasks.sh metaworld \
  --suite easy --episodes-per-task 2 --sample --seed 7

# Dry-run without installing MetaWorld (verifies VLM service + JSON schema)
RUN=./results/metaworld_dryrun bash starRUA/eval/robot/eval_robot_tasks.sh metaworld \
  --dry-run-dummy --check-service
```
