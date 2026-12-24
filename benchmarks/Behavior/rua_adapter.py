"""BEHAVIOR-1K (OmniGibson R1Pro 23-DoF mobile bimanual) adapter for StarRUA VLM agents."""

import math
from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter

ARM7 = ("j1", "j2", "j3", "j4", "j5", "j6", "j7")
TORSO4 = ("j1", "j2", "j3", "j4")
BEHAVIOR_SCHEMA = {
    "base": ("vx", "vy", "vyaw"),
    "torso": TORSO4,
    "left_arm": ARM7,
    "left_gripper": ("width",),
    "right_arm": ARM7,
    "right_gripper": ("width",),
}


def _extract_proprio23(obs: dict) -> np.ndarray:
    for key in ("robot_r1::proprio", "proprio", "state"):
        if key in obs and obs[key] is not None:
            arr = np.asarray(obs[key], dtype=np.float64).reshape(-1)
            if arr.size >= 23:
                return arr[:23]
            out = np.zeros(23, dtype=np.float64)
            out[: arr.size] = arr
            return out
    return np.zeros(23, dtype=np.float64)


def _extract_behavior_views(obs: dict) -> dict[str, np.ndarray]:
    views: dict[str, np.ndarray] = {}
    for cam_name, hints in (
        ("head", ("head", "zed_link")),
        ("left_wrist", ("left_wrist", "left_realsense")),
        ("right_wrist", ("right_wrist", "right_realsense")),
    ):
        for key, val in obs.items():
            low = str(key).lower()
            if isinstance(val, np.ndarray) and val.ndim == 3 and any(h in low for h in hints):
                views[cam_name] = np.ascontiguousarray(val[..., :3], dtype=np.uint8)
                break
    if not views:
        raise KeyError("No R1Pro camera RGB arrays found in BEHAVIOR observation")
    return views


class BehaviorAdapter(RUABenchmarkAdapter):
    """BEHAVIOR-1K R1Pro 23-DoF whole-body mobile bimanual adapter."""

    name = "behavior"
    action_schema = BEHAVIOR_SCHEMA
    default_max_steps = 1000
    default_max_turns = 80

    def __init__(self, *, max_step_delta: float = 0.08, max_substeps: int = 16):
        self.max_step_delta = float(max_step_delta)
        self.max_substeps = int(max_substeps)

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {
            "head": "egocentric head camera mounted on the R1Pro mobile humanoid.",
            "left_wrist": "left wrist camera attached to the left arm gripper.",
            "right_wrist": "right wrist camera attached to the right arm gripper.",
        }

    def extra_env_notes(self) -> tuple[str, ...]:
        return (
            "base commands (vx, vy, vyaw) control mobile navigation; torso (4) and left/right arm joints (7 each) are in"
            " radians; gripper width is in [-1.0, 1.0].",
        )

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        p = _extract_proprio23(obs)
        state = {
            "base": {
                "vx": round(float(p[0]), 3) + 0.0,
                "vy": round(float(p[1]), 3) + 0.0,
                "vyaw": round(float(p[2]), 3) + 0.0,
            },
            "torso": {k: round(float(p[3 + i]), 3) + 0.0 for i, k in enumerate(TORSO4)},
            "left_arm": {k: round(float(p[7 + i]), 3) + 0.0 for i, k in enumerate(ARM7)},
            "left_gripper": {"width": round(float(p[14]), 3) + 0.0},
            "right_arm": {k: round(float(p[15 + i]), 3) + 0.0 for i, k in enumerate(ARM7)},
            "right_gripper": {"width": round(float(p[22]), 3) + 0.0},
        }
        return state, _extract_behavior_views(obs)

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"
        delta = np.array(
            [
                action["base"]["vx"],
                action["base"]["vy"],
                action["base"]["vyaw"],
                *[action["torso"][k] for k in TORSO4],
                *[action["left_arm"][k] for k in ARM7],
                action["left_gripper"]["width"],
                *[action["right_arm"][k] for k in ARM7],
                action["right_gripper"]["width"],
            ],
            dtype=np.float64,
        )
        n_sub = max(
            1,
            min(
                remaining_steps,
                self.max_substeps,
                int(math.ceil(float(np.max(np.abs(delta))) / max(self.max_step_delta, 1e-6))),
            ),
        )
        step_cmd = np.clip(delta / n_sub, -1.0, 1.0).astype(np.float32)
        steps = 0
        for _ in range(n_sub):
            step_out = env.step(step_cmd)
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
