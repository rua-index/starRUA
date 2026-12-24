"""SIMPLE Unitree G1 whole-body humanoid manipulation adapter for StarRUA VLM agents."""

import math
from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter

POSE6 = ("x", "y", "z", "roll", "pitch", "yaw")
SIMPLE_SCHEMA = {
    "base": ("vx", "vy", "vyaw"),
    "torso": ("roll", "pitch", "yaw"),
    "left_arm": POSE6,
    "left_gripper": ("width",),
    "right_arm": POSE6,
    "right_gripper": ("width",),
}


def _extract_ego(obs: dict) -> np.ndarray:
    for key in ("ego", "head_rgb", "ego_view", "rgb", "image"):
        val = obs.get(key)
        if isinstance(val, np.ndarray) and val.ndim == 3:
            return np.ascontiguousarray(val[..., :3], dtype=np.uint8)
    raise KeyError("No egocentric RGB frame found in SIMPLE observation")


class SimpleHumanoidAdapter(RUABenchmarkAdapter):
    """Whole-body humanoid adapter (`base` + `torso` + dual 6-DoF EEF arms & grippers)."""

    name = "simple"
    action_schema = SIMPLE_SCHEMA
    default_max_steps = 500
    default_max_turns = 60

    def __init__(self, *, max_pos_step_cm: float = 2.0, max_rot_step_rad: float = 0.1, max_substeps: int = 12):
        self.max_pos_step_cm = float(max_pos_step_cm)
        self.max_rot_step_rad = float(max_rot_step_rad)
        self.max_substeps = int(max_substeps)

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {"ego": "egocentric head camera of the Unitree G1 humanoid viewing the workspace."}

    def extra_env_notes(self) -> tuple[str, ...]:
        return (
            "base (vx, vy, vyaw) moves the humanoid base; arm xyz deltas are in cm and rotations are in radians; gripper"
            " width is in [0.0, 1.0].",
        )

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        s = np.asarray(obs.get("state", np.zeros(20)), dtype=np.float64).reshape(-1)
        if s.size < 20:
            padded = np.zeros(20, dtype=np.float64)
            padded[: s.size] = s
            s = padded
        state = {
            "base": {
                "vx": round(float(s[0]), 3) + 0.0,
                "vy": round(float(s[1]), 3) + 0.0,
                "vyaw": round(float(s[2]), 3) + 0.0,
            },
            "torso": {
                "roll": round(float(s[3]), 3) + 0.0,
                "pitch": round(float(s[4]), 3) + 0.0,
                "yaw": round(float(s[5]), 3) + 0.0,
            },
            "left_arm": {k: round(float(s[6 + i]), 2) + 0.0 for i, k in enumerate(POSE6)},
            "left_gripper": {"width": round(float(s[12]), 3) + 0.0},
            "right_arm": {k: round(float(s[13 + i]), 2) + 0.0 for i, k in enumerate(POSE6)},
            "right_gripper": {"width": round(float(s[19]), 3) + 0.0},
        }
        return state, {"ego": _extract_ego(obs)}

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"
        la, ra = action["left_arm"], action["right_arm"]
        pos_max = max(abs(la["x"]), abs(la["y"]), abs(la["z"]), abs(ra["x"]), abs(ra["y"]), abs(ra["z"]))
        rot_max = max(
            abs(la["roll"]),
            abs(la["pitch"]),
            abs(la["yaw"]),
            abs(ra["roll"]),
            abs(ra["pitch"]),
            abs(ra["yaw"]),
        )
        n_sub = max(
            1,
            min(
                remaining_steps,
                self.max_substeps,
                max(
                    int(math.ceil(pos_max / max(self.max_pos_step_cm, 1e-6))),
                    int(math.ceil(rot_max / max(self.max_rot_step_rad, 1e-6))),
                ),
            ),
        )
        vec = np.array(
            [
                action["base"]["vx"],
                action["base"]["vy"],
                action["base"]["vyaw"],
                action["torso"]["roll"] / n_sub,
                action["torso"]["pitch"] / n_sub,
                action["torso"]["yaw"] / n_sub,
                la["x"] / (100.0 * n_sub),
                la["y"] / (100.0 * n_sub),
                la["z"] / (100.0 * n_sub),
                la["roll"] / n_sub,
                la["pitch"] / n_sub,
                la["yaw"] / n_sub,
                float(np.clip(action["left_gripper"]["width"], -1.0, 1.0)),
                ra["x"] / (100.0 * n_sub),
                ra["y"] / (100.0 * n_sub),
                ra["z"] / (100.0 * n_sub),
                ra["roll"] / n_sub,
                ra["pitch"] / n_sub,
                ra["yaw"] / n_sub,
                float(np.clip(action["right_gripper"]["width"], -1.0, 1.0)),
            ],
            dtype=np.float32,
        )
        steps = 0
        for _ in range(n_sub):
            step_out = env.step(vec)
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
