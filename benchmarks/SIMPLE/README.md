# SIMPLE

Closed-loop StarRUA VLM evaluation on SIMPLE (Unitree G1 whole-body humanoid manipulation), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Observation and action schema

- **Camera**: `ego`
- **State / Action JSON** (`base` + `torso` + dual 6-DoF EEF arms & grippers):

```json
{
  "base": {"vx": 0.0, "vy": 0.0, "vyaw": 0.0},
  "torso": {"roll": 0.0, "pitch": 0.0, "yaw": 0.0},
  "left_arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
  "left_gripper": {"width": 0.0},
  "right_arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
  "right_gripper": {"width": 0.0}
}
```

## 2. Evaluate with a VLM service

```bash
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

VLM_BASE_URL=http://127.0.0.1:8000/v1 MODEL=Qwen3.5-9B RUN=./results/simple_dryrun \
  bash starRUA/eval/robot/eval_robot_tasks.sh simple --dry-run-dummy --check-service
```

For the full isolated 12-task SIMPLE humanoid service, connect via [starRoboEval](../../starRUA/eval/robot/starroboeval.py) (`--benchmark simple`).
