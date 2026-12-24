"""EvoDexBench dexterous hand manipulation adapter for StarRUA VLM agents."""

import math
from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter

WRIST6 = ("x", "y", "z", "roll", "pitch", "yaw")
FINGERS6 = ("thumb", "index", "middle", "ring", "pinky", "spread")
EVODEX_SCHEMA = {
    "wrist": WRIST6,
    "hand": FINGERS6,
}


class EvoDexBenchAdapter(RUABenchmarkAdapter):
    """Dexterous wrist + 6-synergy finger adapter (`front` and optional `wrist` camera)."""

    name = "evodexbench"
    action_schema = EVODEX_SCHEMA
    default_max_steps = 400
    default_max_turns = 50

    def __init__(self, *, max_pos_step_cm: float = 1.5, max_rot_step_rad: float = 0.08, max_substeps: int = 12):
        self.max_pos_step_cm = float(max_pos_step_cm)
        self.max_rot_step_rad = float(max_rot_step_rad)
        self.max_substeps = int(max_substeps)

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {
            "front": "fixed third-person camera viewing the dexterous hand and object.",
            "wrist": "camera near the dexterous hand wrist.",
        }

    def extra_env_notes(self) -> tuple[str, ...]:
        return (
            "wrist xyz deltas are in cm and roll/pitch/yaw in radians; hand synergy values (thumb..pinky, spread) are in"
            " [0.0, 1.0].",
        )

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        s = np.asarray(obs.get("state", np.zeros(12)), dtype=np.float64).reshape(-1)
        if s.size < 12:
            padded = np.zeros(12, dtype=np.float64)
            padded[: s.size] = s
            s = padded
        state = {
            "wrist": {k: round(float(s[i]), 2) + 0.0 for i, k in enumerate(WRIST6)},
            "hand": {k: round(float(s[6 + i]), 3) + 0.0 for i, k in enumerate(FINGERS6)},
        }
        views: dict[str, np.ndarray] = {}
        for cam_name, candidates in (
            ("front", ("front", "third_person", "rgb", "image")),
            ("wrist", ("wrist", "hand_rgb")),
        ):
            for key in candidates:
                val = obs.get(key)
                if isinstance(val, np.ndarray) and val.ndim == 3:
                    views[cam_name] = np.ascontiguousarray(val[..., :3], dtype=np.uint8)
                    break
        if not views:
            raise KeyError("No RGB frames found in EvoDexBench observation")
        return state, views

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"
        w = action["wrist"]
        h = action["hand"]
        pos_max = max(abs(w["x"]), abs(w["y"]), abs(w["z"]))
        rot_max = max(abs(w["roll"]), abs(w["pitch"]), abs(w["yaw"]))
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
                w["x"] / (100.0 * n_sub),
                w["y"] / (100.0 * n_sub),
                w["z"] / (100.0 * n_sub),
                w["roll"] / n_sub,
                w["pitch"] / n_sub,
                w["yaw"] / n_sub,
                *[float(h[k]) / n_sub for k in FINGERS6],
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
