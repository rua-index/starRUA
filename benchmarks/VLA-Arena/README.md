# VLA-Arena (StarRUA)

Closed-loop StarRUA VLM evaluation on [VLA-Arena](https://github.com/PKU-Alignment/VLA-Arena) across its 11 suites and 3 difficulty levels (`L0`–`L2`), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Simulator setup

Follow the upstream [VLA-Arena](https://github.com/PKU-Alignment/VLA-Arena) installation so `vla_arena` is importable in your simulator Python environment (`SIM_PYTHON`).

## 2. Observation and action schema

VLA-Arena uses a robosuite Franka Panda arm, so [rua_adapter.py](rua_adapter.py) reuses the LIBERO OSC pose-tracking controller ([starrua_libero_control.py](../LIBERO/starrua_libero_control.py)):

- **Cameras** (180°-rotated): `agentview`, `wrist`
- **State / Action JSON** (cm & rad):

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

RUN=./results/vla_arena bash starRUA/eval/robot/eval_robot_tasks.sh vla_arena \
  --suite safety_static_obstacles --level 0 --episodes-per-task 2 --sample --seed 7
```

Pass `--suite all` to evaluate all 11 suites.
