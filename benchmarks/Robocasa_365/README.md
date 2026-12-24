# RoboCasa365 (StarRUA)

Closed-loop StarRUA VLM evaluation on [RoboCasa365](https://robocasa.ai/) (PandaOmron single-arm mobile manipulator), implemented in [rua_adapter.py](rua_adapter.py).

## 1. Simulator setup

Install upstream `robosuite` and `robocasa` in a dedicated simulator environment (`SIM_PYTHON`):

```bash
conda create -n robocasa365 python=3.11 -y
conda activate robocasa365

git clone https://github.com/ARISE-Initiative/robosuite.git
git clone https://github.com/robocasa/robocasa.git robocasa365
pip install -e robosuite -e robocasa365
pip install gymnasium mujoco pillow

python -m robocasa.scripts.download_kitchen_assets
python robocasa365/robocasa/scripts/setup_macros.py
```

For headless Linux rendering, export `MUJOCO_GL=egl`.

## 2. Observation and action schema

- **Cameras**: `agentview_left`, `agentview_right`, `eye_in_hand`
- **State / Action JSON** (cm & rad; mapped to the 12-D PandaOmron action vector `eef_pos + eef_rot + gripper_close + base_motion + control_mode`):

```json
{
  "arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
  "gripper": {"width": 0.0},
  "base": {"x": 0.0, "y": 0.0, "yaw": 0.0},
  "control_mode": {"arm_mode": 1.0}
}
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

RUN=./results/robocasa365 bash starRUA/eval/robot/eval_robot_tasks.sh robocasa365 \
  --suite robocasa/OpenDrawer --episodes-per-task 5

# Dry-run without installing RoboCasa
RUN=./results/robocasa365_dryrun bash starRUA/eval/robot/eval_robot_tasks.sh robocasa365 \
  --dry-run-dummy --check-service
```
