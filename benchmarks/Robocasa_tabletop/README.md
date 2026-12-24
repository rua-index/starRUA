# RoboCasa Tabletop (GR1)

Closed-loop StarRUA VLM evaluation on RoboCasa Tabletop (GR1 bimanual 29-DoF kitchen manipulation), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Observation and action schema

- **Camera**: `ego_view`
- **State / Action JSON** (29-DoF: dual 7-DoF arms, dual 6-DoF hands, 3-DoF waist):

```json
{
  "left_arm": {"j1": 0.0, "j2": 0.0, "j3": 0.0, "j4": 0.0, "j5": 0.0, "j6": 0.0, "j7": 0.0},
  "left_hand": {"h1": 0.0, "h2": 0.0, "h3": 0.0, "h4": 0.0, "h5": 0.0, "h6": 0.0},
  "right_arm": {"j1": 0.0, "j2": 0.0, "j3": 0.0, "j4": 0.0, "j5": 0.0, "j6": 0.0, "j7": 0.0},
  "right_hand": {"h1": 0.0, "h2": 0.0, "h3": 0.0, "h4": 0.0, "h5": 0.0, "h6": 0.0},
  "waist": {"w1": 0.0, "w2": 0.0, "w3": 0.0}
}
```

## 2. Evaluate with a VLM service

```bash
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

VLM_BASE_URL=http://127.0.0.1:8000/v1 MODEL=Qwen3.5-9B RUN=./results/robocasa_tabletop_dryrun \
  bash starRUA/eval/robot/eval_robot_tasks.sh robocasa_tabletop --dry-run-dummy --check-service
```

For the full isolated 24-task RoboCasa Tabletop service, connect via [starRoboEval](../../starRUA/eval/robot/starroboeval.py) (`--benchmark robocasa_tabletop`).
