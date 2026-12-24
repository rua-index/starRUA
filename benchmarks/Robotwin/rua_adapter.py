"""RoboTwin 2.0 bimanual 14-DoF adapter for StarRUA VLM agents."""

import math
from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter

ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")
ROBOTWIN_SCHEMA = {
    "left_arm": ARM_JOINTS,
    "left_gripper": ("width",),
    "right_arm": ARM_JOINTS,
    "right_gripper": ("width",),
}


def _extract_qpos14(obs: Any) -> np.ndarray:
    if isinstance(obs, dict):
        for key in ("joint_action", "qpos", "state", "endpose"):
            if key in obs and obs[key] is not None:
                arr = np.asarray(obs[key], dtype=np.float64).reshape(-1)
                if arr.size >= 14:
                    return arr[:14]
        if "observation" in obs and isinstance(obs["observation"], dict):
            return _extract_qpos14(obs["observation"])
    return np.zeros(14, dtype=np.float64)


def _extract_bimanual_views(obs: dict) -> dict[str, np.ndarray]:
    cam_src = obs.get("observation", obs) if isinstance(obs, dict) else {}
    mapping = {
        "head": ("head_camera", "cam_high", "head", "head_rgb"),
        "left_wrist": ("left_camera", "cam_left_wrist", "left_wrist", "left_rgb"),
        "right_wrist": ("right_camera", "cam_right_wrist", "right_wrist", "right_rgb"),
    }
    views: dict[str, np.ndarray] = {}
    for cam_name, candidates in mapping.items():
        for key in candidates:
            val = cam_src.get(key) if isinstance(cam_src, dict) else None
            if isinstance(val, dict) and "rgb" in val:
                val = val["rgb"]
            if isinstance(val, np.ndarray):
                views[cam_name] = np.ascontiguousarray(val[..., :3], dtype=np.uint8)
                break
    if not views:
        raise KeyError("No RoboTwin camera RGB arrays found in observation")
    return views


class RoboTwinAdapter(RUABenchmarkAdapter):
    """Bimanual 14-DoF joint-space adapter (`left_arm/left_gripper` + `right_arm/right_gripper`)."""

    name = "robotwin"
    action_schema = ROBOTWIN_SCHEMA
    default_max_steps = 400
    default_max_turns = 50

    def __init__(self, *, max_joint_step_rad: float = 0.08, max_substeps: int = 16):
        self.max_joint_step_rad = float(max_joint_step_rad)
        self.max_substeps = int(max_substeps)

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {
            "head": "fixed overhead camera viewing both robot arms and the tabletop workspace.",
            "left_wrist": "wrist camera mounted on the left arm gripper.",
            "right_wrist": "wrist camera mounted on the right arm gripper.",
        }

    def extra_env_notes(self) -> tuple[str, ...]:
        return ("arm joint positions j1..j6 are in radians; gripper width is in [0.0, 1.0] (0 closed, 1 open).",)

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        q = _extract_qpos14(obs)
        state = {
            "left_arm": {k: round(float(q[i]), 3) + 0.0 for i, k in enumerate(ARM_JOINTS)},
            "left_gripper": {"width": round(float(q[6]), 3) + 0.0},
            "right_arm": {k: round(float(q[7 + i]), 3) + 0.0 for i, k in enumerate(ARM_JOINTS)},
            "right_gripper": {"width": round(float(q[13]), 3) + 0.0},
        }
        return state, _extract_bimanual_views(obs)

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"
        cur = _extract_qpos14(obs)
        delta = np.array(
            [
                *[action["left_arm"][k] for k in ARM_JOINTS],
                action["left_gripper"]["width"],
                *[action["right_arm"][k] for k in ARM_JOINTS],
                action["right_gripper"]["width"],
            ],
            dtype=np.float64,
        )
        target = cur + delta
        target[6] = float(np.clip(target[6], 0.0, 1.0))
        target[13] = float(np.clip(target[13], 0.0, 1.0))

        n_sub = max(
            1,
            min(
                remaining_steps,
                self.max_substeps,
                int(math.ceil(float(np.max(np.abs(delta))) / max(self.max_joint_step_rad, 1e-6))),
            ),
        )
        steps = 0
        for idx in range(1, n_sub + 1):
            waypoint = (cur + (target - cur) * (idx / n_sub)).astype(np.float32)
            step_out = env.step(waypoint)
            if len(step_out) == 5:
                obs, _, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                obs, _, done, info = step_out
            steps += 1
            if isinstance(info, dict) and bool(info.get("success", False)):
                return obs, steps, True, "success"
            if done:
                return obs, steps, False, "terminated"
        return obs, steps, False, "reached"
