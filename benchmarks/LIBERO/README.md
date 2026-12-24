# LIBERO & LIBERO-Pro (StarRUA)

Closed-loop StarRUA VLM evaluation on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (`libero_goal`, `libero_spatial`, `libero_object`, `libero_10`, `libero_90`) and [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO).

![LIBERO Example](example.gif)

## 1. Simulator setup

Follow the upstream [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) installation (Python 3.10 recommended) or use [install_libero.sh](install_libero.sh):

```bash
pip install numpy==1.24.4 mujoco==3.2.3 pillow
```

For **LIBERO-Pro**, install the [LIBERO-Pro fork](https://github.com/Zxy-MLlab/LIBERO-PRO) into a separate Python environment (`PRO_PYTHON`) and point `LIBERO_CONFIG_PATH` to its `config.yaml` with the [Pro task assets](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro).

## 2. Observation and action schema

- **Cameras** (512×512, 180°-rotated): `agentview`, `wrist`
- **State / Action JSON** (cm & rad, executed by [starrua_libero_control.py](starrua_libero_control.py)):

```json
{"arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}
```

## 3. Evaluate with a VLM service

Start vLLM or SGLang on the GPU host:

```bash
bash scripts/serve_vlm.sh vllm /path/to/checkpoint
```

Run standard LIBERO or LIBERO-Pro from the repository root:

```bash
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen3.5-9B

# Standard LIBERO
RUN=./results/libero bash starRUA/eval/robot/eval_robot_tasks.sh libero \
  --suite libero_goal --task-ids 0 --trial-ids 0 --sample --seed 7

# LIBERO-Pro
LIBERO_PYTHON="$PRO_PYTHON" LIBERO_CONFIG_PATH="$PRO_CONFIG" RUN=./results/libero_pro \
  bash starRUA/eval/robot/eval_robot_tasks.sh libero_pro \
  --suite libero_goal --perturbation lan --task-ids 0 --trial-ids 0 --sample --seed 7
```

Leaving `VLM_BASE_URL` unset evaluates a local Hugging Face checkpoint via [policy_process.py](policy_process.py). See [starRUA/eval/robot/README.md](../../starRUA/eval/robot/README.md) for full CLI flags and manifests.
