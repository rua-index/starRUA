# BEHAVIOR-1K

Closed-loop StarRUA VLM evaluation on [BEHAVIOR-1K](https://behavior.stanford.edu/) (OmniGibson R1Pro 23-DoF mobile bimanual household tasks), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Observation and action schema

- **Cameras**: `head`, `left_wrist`, `right_wrist`
- **State / Action JSON** (23-DoF: mobile `base`, 4-DoF `torso`, dual 7-DoF `left_arm`/`right_arm`, dual grippers):

```json
{
  "base": {"vx": 0.0, "vy": 0.0, "vyaw": 0.0},
  "torso": {"j1": 0.0, "j2": 0.0, "j3": 0.0, "j4": 0.0},
  "left_arm": {"j1": 0.0, "j2": 0.0, "j3": 0.0, "j4": 0.0, "j5": 0.0, "j6": 0.0, "j7": 0.0},
  "left_gripper": {"width": 0.0},
  "right_arm": {"j1": 0.0, "j2": 0.0, "j3": 0.0, "j4": 0.0, "j5": 0.0, "j6": 0.0, "j7": 0.0},
  "right_gripper": {"width": 0.0}
}
```

## 2. Evaluate with a VLM service

```bash
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

VLM_BASE_URL=http://127.0.0.1:8000/v1 MODEL=Qwen3.5-9B RUN=./results/behavior_dryrun \
  bash starRUA/eval/robot/eval_robot_tasks.sh behavior --dry-run-dummy --check-service
```

For the full isolated OmniGibson BEHAVIOR service, connect via [starRoboEval](../../starRUA/eval/robot/starroboeval.py) (`--benchmark behavior`).
