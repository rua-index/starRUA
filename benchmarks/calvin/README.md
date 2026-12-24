# CALVIN (StarRUA)

Closed-loop StarRUA VLM evaluation on [CALVIN](https://github.com/mees/calvin) long-horizon 1–5 task chains, implemented in [rua_adapter.py](rua_adapter.py).

## 1. Simulator and dataset setup

Install the upstream [CALVIN](https://github.com/mees/calvin) environment (`SIM_PYTHON`) and download the validation split containing `validation/.hydra/merged_config.yaml`. The standard evaluation sequence file is included at [eval_sequences.json](eval_sequences.json).

## 2. Observation and action schema

- **Cameras**: `static` (`rgb_static`), `gripper` (`rgb_gripper`)
- **State / Action JSON** (cm & rad; Franka Panda 7-DoF EEF + gripper):

```json
{"arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}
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

RUN=./results/calvin bash starRUA/eval/robot/eval_robot_tasks.sh calvin \
  --dataset-path /path/to/calvin/task_D_D \
  --calvin-conf-path /path/to/calvin/calvin_models/conf \
  --eval-sequences-path benchmarks/calvin/eval_sequences.json \
  --max-tasks 10

# Dry-run without installing CALVIN
RUN=./results/calvin_dryrun bash starRUA/eval/robot/eval_robot_tasks.sh calvin \
  --dry-run-dummy --check-service
```
