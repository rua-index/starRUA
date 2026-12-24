# DOMINO

Closed-loop StarRUA VLM evaluation on DOMINO (35 dynamic-object bimanual manipulation tasks), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Observation and action schema

- **Cameras**: `head`, `left_wrist`, `right_wrist`
- **State / Action JSON** (14-DoF bimanual joint deltas in rad + grippers in `[0.0, 1.0]`, tuned with responsive substeps for moving targets):

```json
{
  "left_arm": {"j1": 0.0, "j2": 0.0, "j3": 0.0, "j4": 0.0, "j5": 0.0, "j6": 0.0},
  "left_gripper": {"width": 0.0},
  "right_arm": {"j1": 0.0, "j2": 0.0, "j3": 0.0, "j4": 0.0, "j5": 0.0, "j6": 0.0},
  "right_gripper": {"width": 0.0}
}
```

## 2. Evaluate with a VLM service

```bash
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

VLM_BASE_URL=http://127.0.0.1:8000/v1 MODEL=Qwen3.5-9B RUN=./results/domino_dryrun \
  bash starRUA/eval/robot/eval_robot_tasks.sh domino --dry-run-dummy --check-service
```

For the full isolated DOMINO service, connect via [starRoboEval](../../starRUA/eval/robot/starroboeval.py) (`--benchmark domino`).
