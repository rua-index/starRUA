# SimplerEnv (StarRUA)

Closed-loop StarRUA VLM evaluation on [SimplerEnv](https://github.com/simpler-env/SimplerEnv) (`widowx_bridge` and `google_robot`), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Simulator setup

Follow the upstream [SimplerEnv](https://github.com/simpler-env/SimplerEnv) installation in a dedicated environment (`SIM_PYTHON`):

```bash
pip install numpy pillow
```

On headless Linux GPUs, ensure Vulkan is configured per the [ManiSkill Vulkan guide](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html#vulkan).

## 2. Observation and action schema

- **Camera**: `third_person` (`widowx_bridge`) or `overhead` (`google_robot`)
- **State / Action JSON** (cm & rad; 7-DoF EEF delta converted to ManiSkill2 position + axis-angle + gripper):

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

RUN=./results/simpler bash starRUA/eval/robot/eval_robot_tasks.sh simpler_env \
  --suite widowx_spoon_on_towel --policy-setup widowx_bridge --episodes-per-task 2

# Dry-run without installing SimplerEnv
RUN=./results/simpler_dryrun bash starRUA/eval/robot/eval_robot_tasks.sh simpler_env \
  --dry-run-dummy --check-service
```
