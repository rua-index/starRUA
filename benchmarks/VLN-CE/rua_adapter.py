"""VLN-CE indoor Vision-Language Navigation adapter for StarRUA VLM agents."""

from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter

VLNCE_SCHEMA = {
    "navigation": ("action", "repeat"),
}
# Habitat VLN-CE standard discrete action IDs
ACTION_NAMES = {0: "STOP", 1: "MOVE_FORWARD", 2: "TURN_LEFT", 3: "TURN_RIGHT"}


class VLNCeAdapter(RUABenchmarkAdapter):
    """Habitat VLN-CE adapter (`rgb` egocentric view, discrete navigation actions 0..3 with repeat)."""

    name = "vln_ce"
    action_schema = VLNCE_SCHEMA
    default_max_steps = 500
    default_max_turns = 120

    def __init__(self, *, max_repeat: int = 4):
        self.max_repeat = int(max_repeat)

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {"rgb": "egocentric forward-facing RGB camera mounted on the mobile indoor robot."}

    def extra_env_notes(self) -> tuple[str, ...]:
        return (
            "navigation.action must be an integer ID: 0=STOP, 1=MOVE_FORWARD (0.25 m), 2=TURN_LEFT (15 deg),"
            " 3=TURN_RIGHT (15 deg).",
            f"navigation.repeat is an integer count in [1, {self.max_repeat}] (ignored when action is 0=STOP).",
        )

    def validate_action(self, action: dict) -> None:
        super().validate_action(action)
        act_id = action["navigation"]["action"]
        repeat = action["navigation"]["repeat"]
        if act_id not in ACTION_NAMES or int(act_id) != act_id:
            raise ValueError(
                f"navigation.action must be one of {tuple(ACTION_NAMES)} (0=STOP, 1=FORWARD, 2=LEFT, 3=RIGHT)"
            )
        if int(repeat) != repeat or not (1 <= int(repeat) <= self.max_repeat):
            raise ValueError(f"navigation.repeat must be an integer in [1, {self.max_repeat}]")

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        pos = np.asarray(obs.get("gps", obs.get("position", [0.0, 0.0])), dtype=np.float64).reshape(-1)
        heading = float(np.asarray(obs.get("compass", obs.get("heading", [0.0])), dtype=np.float64).reshape(-1)[0])
        state = {
            "navigation": {
                "x_m": round(float(pos[0]), 2) + 0.0 if pos.size >= 1 else 0.0,
                "y_m": round(float(pos[1]), 2) + 0.0 if pos.size >= 2 else 0.0,
                "heading_rad": round(heading, 2) + 0.0,
            }
        }
        frame = None
        for key in ("rgb", "front", "image"):
            val = obs.get(key)
            if isinstance(val, np.ndarray) and val.ndim == 3:
                frame = np.ascontiguousarray(val[..., :3], dtype=np.uint8)
                break
        if frame is None:
            raise KeyError("No RGB frame found in VLN-CE observation")
        return state, {"rgb": frame}

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"
        act_id = int(action["navigation"]["action"])
        repeat = 1 if act_id == 0 else min(remaining_steps, int(action["navigation"]["repeat"]))
        steps = 0
        for _ in range(repeat):
            step_out = env.step(act_id)
            if len(step_out) == 5:
                obs, _, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                obs, _, done, info = step_out
            steps += 1
            success = isinstance(info, dict) and bool(info.get("success", False))
            if success:
                return obs, steps, True, "success"
            if act_id == 0 or done:
                return obs, steps, False, "stopped" if act_id == 0 else "terminated"
        return obs, steps, False, "reached"
