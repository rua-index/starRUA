"""CALVIN tabletop Franka Panda adapter for StarRUA VLM agents."""

import math
from pathlib import Path
from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter


def make_env(dataset_path: str):
    """Initialize the CALVIN environment without the tactile sensor to avoid OpenGL conflicts."""
    import hydra
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(Path(dataset_path) / "validation" / ".hydra" / "merged_config.yaml")
    if hasattr(cfg.env, "cameras") and "tactile" in cfg.env.cameras:
        cfg.env.cameras = OmegaConf.create({k: v for k, v in cfg.env.cameras.items() if k != "tactile"})
    return hydra.utils.instantiate(cfg.env, show_gui=False, use_vr=False, use_scene_info=True)


def load_lang_task(conf_path: str):
    """Load CALVIN validation annotations and task oracle."""
    import hydra
    from omegaconf import OmegaConf

    conf_dir = Path(conf_path)
    task_oracle = hydra.utils.instantiate(OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
    return val_annotations, task_oracle


CALVIN_SCHEMA = {
    "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "gripper": ("width",),
}


class CalvinAdapter(RUABenchmarkAdapter):
    """CALVIN 7-DoF Franka Panda adapter supporting single-task and 5-step chained evaluation."""

    name = "calvin"
    action_schema = CALVIN_SCHEMA
    default_max_steps = 360
    default_max_turns = 50
    max_gripper_width_cm = 8.0

    def __init__(
        self,
        *,
        max_pos_step_cm: float = 2.0,
        max_rot_step_rad: float = 0.05,
        max_substeps: int = 20,
        task_oracle: Any = None,
        start_info: Any = None,
        subtask: str | None = None,
    ):
        self.max_pos_step_cm = float(max_pos_step_cm)
        self.max_rot_step_rad = float(max_rot_step_rad)
        self.max_substeps = int(max_substeps)
        self.task_oracle = task_oracle
        self.start_info = start_info
        self.subtask = subtask

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {
            "static": "a fixed third-person camera overlooking the CALVIN tabletop play environment.",
            "gripper": "a wrist-mounted camera attached to the Franka Panda gripper.",
        }

    def extra_env_notes(self) -> tuple[str, ...]:
        return (
            f"gripper width is in [0.0, {self.max_gripper_width_cm:.1f}] cm (0.0 closed,"
            f" {self.max_gripper_width_cm:.1f} open).",
        )

    def _extract_robot_obs(self, obs: dict) -> tuple[np.ndarray, np.ndarray, float]:
        # CALVIN robot_obs (15,): [ee_pos(3) m, ee_ori(3) rad, gripper_width(1) m, joint_pos(7), gripper_action(1)]
        vec = np.asarray(obs["robot_obs"], dtype=np.float64).reshape(-1)
        pos_cm = vec[0:3] * 100.0
        euler = vec[3:6]
        width_cm = float(np.clip(vec[6] * 100.0, 0.0, self.max_gripper_width_cm))
        return pos_cm, euler, width_cm

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        pos_cm, euler, width_cm = self._extract_robot_obs(obs)
        state = {
            "arm": {
                "x": round(float(pos_cm[0]), 1) + 0.0,
                "y": round(float(pos_cm[1]), 1) + 0.0,
                "z": round(float(pos_cm[2]), 1) + 0.0,
                "roll": round(float(euler[0]), 2) + 0.0,
                "pitch": round(float(euler[1]), 2) + 0.0,
                "yaw": round(float(euler[2]), 2) + 0.0,
            },
            "gripper": {"width": round(width_cm, 1) + 0.0},
        }
        rgb_obs = obs["rgb_obs"]
        views = {
            "static": np.ascontiguousarray(rgb_obs["rgb_static"], dtype=np.uint8),
            "gripper": np.ascontiguousarray(rgb_obs["rgb_gripper"], dtype=np.uint8),
        }
        return state, views

    def _check_success(self, env: Any, info: Any) -> bool:
        if self.task_oracle is not None and self.start_info is not None and self.subtask is not None:
            current_info = env.get_info()
            solved = self.task_oracle.get_task_info_for_set(self.start_info, current_info, {self.subtask})
            return len(solved) > 0
        return isinstance(info, dict) and bool(info.get("success", False))

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"

        arm = action["arm"]
        delta_pos_cm = np.array([arm["x"], arm["y"], arm["z"]], dtype=np.float64)
        delta_rot = np.array([arm["roll"], arm["pitch"], arm["yaw"]], dtype=np.float64)
        start_pos_cm, start_euler, start_width = self._extract_robot_obs(obs)
        target_pos_cm = start_pos_cm + delta_pos_cm
        target_euler = start_euler + delta_rot
        target_width = float(np.clip(start_width + action["gripper"]["width"], 0.0, self.max_gripper_width_cm))

        # CALVIN relative gripper action: +1 opens, -1 closes.
        grip_cmd = 1.0 if target_width >= (0.5 * self.max_gripper_width_cm) else -1.0

        pos_steps = int(math.ceil(float(np.max(np.abs(delta_pos_cm))) / max(self.max_pos_step_cm, 1e-6)))
        rot_steps = int(math.ceil(float(np.max(np.abs(delta_rot))) / max(self.max_rot_step_rad, 1e-6)))
        limit = max(1, min(remaining_steps, self.max_substeps, max(pos_steps, rot_steps) + 2))

        steps = 0
        outcome = "substep_limit"
        for _ in range(limit):
            cur_pos_cm, cur_euler, _ = self._extract_robot_obs(obs)
            pos_err_cm = target_pos_cm - cur_pos_cm
            rot_err = target_euler - cur_euler
            if steps > 0 and float(np.linalg.norm(pos_err_cm)) <= 0.5 and float(np.linalg.norm(rot_err)) <= 0.04:
                outcome = "reached"
                break

            cmd_pos = np.clip(pos_err_cm / self.max_pos_step_cm, -1.0, 1.0)
            cmd_rot = np.clip(rot_err / self.max_rot_step_rad, -1.0, 1.0)
            low_action = np.array(
                [cmd_pos[0], cmd_pos[1], cmd_pos[2], cmd_rot[0], cmd_rot[1], cmd_rot[2], grip_cmd],
                dtype=np.float32,
            )
            obs, _, done, info = env.step(low_action)
            steps += 1
            if self._check_success(env, info):
                return obs, steps, True, "success"
            if done:
                return obs, steps, False, "terminated"

        return obs, steps, False, outcome
