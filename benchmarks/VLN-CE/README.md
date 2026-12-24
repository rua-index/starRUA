# VLN-CE

Closed-loop StarRUA VLM evaluation on VLN-CE (Habitat continuous indoor vision-language navigation), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Observation and action schema

- **Camera**: `rgb` (egocentric forward view)
- **Action JSON** (`action` in `{0: STOP, 1: MOVE_FORWARD, 2: TURN_LEFT, 3: TURN_RIGHT}`, `repeat` in `1..4`):

```json
{"navigation": {"action": 1, "repeat": 1}}
```

## 2. Evaluate with a VLM service

```bash
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

VLM_BASE_URL=http://127.0.0.1:8000/v1 MODEL=Qwen3.5-9B RUN=./results/vlnce_dryrun \
  bash starRUA/eval/robot/eval_robot_tasks.sh vln_ce --dry-run-dummy --check-service
```

For the full isolated 373-route R2R `val_unseen` VLN-CE service, connect via [starRoboEval](../../starRUA/eval/robot/starroboeval.py) (`--benchmark vln_ce`).
