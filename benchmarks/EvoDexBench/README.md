# EvoDexBench

Closed-loop StarRUA VLM evaluation on EvoDexBench (dexterous hand manipulation), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Observation and action schema

- **Cameras**: `front`, `wrist`
- **State / Action JSON** (6-DoF wrist pose in cm/rad + 6-DoF hand finger synergies):

```json
{
  "wrist": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
  "hand": {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0, "spread": 0.0}
}
```

## 2. Evaluate with a VLM service

```bash
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

VLM_BASE_URL=http://127.0.0.1:8000/v1 MODEL=Qwen3.5-9B RUN=./results/evodex_dryrun \
  bash starRUA/eval/robot/eval_robot_tasks.sh evodexbench --dry-run-dummy --check-service
```
