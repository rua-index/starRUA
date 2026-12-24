# RoboTwin 2.0

Closed-loop StarRUA VLM evaluation on [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) (50 bimanual manipulation tasks), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Simulator setup

Follow the upstream [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) installation in a dedicated simulator environment (`SIM_PYTHON`).

## 2. Observation and action schema

- **Cameras**: `head`, `left_wrist`, `right_wrist`
- **State / Action JSON** (14-DoF bimanual joint angles in rad + grippers in `[0.0, 1.0]`):

```json
{
  "left_arm": {"j1": 0.0, "j2": 0.0, "j3": 0.0, "j4": 0.0, "j5": 0.0, "j6": 0.0},
  "left_gripper": {"width": 0.0},
  "right_arm": {"j1": 0.0, "j2": 0.0, "j3": 0.0, "j4": 0.0, "j5": 0.0, "j6": 0.0},
  "right_gripper": {"width": 0.0}
}
```

## 3. Evaluate with a VLM service

```bash
# GPU host: serve checkpoint via vLLM or SGLang
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

# Dry-run without installing RoboTwin
VLM_BASE_URL=http://127.0.0.1:8000/v1 MODEL=Qwen3.5-9B RUN=./results/robotwin_dryrun \
  bash starRUA/eval/robot/eval_robot_tasks.sh robotwin --dry-run-dummy --check-service
```

For the full isolated 50-task RoboTwin benchmark service, you can also run via [starRoboEval](../../starRUA/eval/robot/starroboeval.py) (`--benchmark robotwin`).
