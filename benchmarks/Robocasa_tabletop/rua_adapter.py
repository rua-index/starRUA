"""RoboCasa Tabletop (GR1 bimanual 29-DoF) adapter for StarRUA VLM agents."""

import math
from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter

ARM7 = ("j1", "j2", "j3", "j4", "j5", "j6", "j7")
HAND6 = ("h1", "h2", "h3", "h4", "h5", "h6")
WAIST3 = ("w1", "w2", "w3")
ROBOCASA_TABLETOP_SCHEMA = {
    "left_arm": ARM7,
    "left_hand": HAND6,
    "right_arm": ARM7,
    "right_hand": HAND6,
    "waist": WAIST3,
}


def _latest(val: Any) -> np.ndarray:
    arr = np.asarray(val)
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


class RoboCasaTabletopAdapter(RUABenchmarkAdapter):
    """GR1 tabletop bimanual adapter (`ego_view` camera, 29-DoF arm + hand + waist joints)."""

    name = "robocasa_tabletop"
    action_schema = ROBOCASA_TABLETOP_SCHEMA
    default_max_steps = 1000
    default_max_turns = 80

    def __init__(self, *, max_joint_step_rad: float = 0.08, max_substeps: int = 16):
        self.max_joint_step_rad = float(max_joint_step_rad)
        self.max_substeps = int(max_substeps)

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {"ego_view": "egocentric head camera of the GR1 humanoid looking down at the kitchen tabletop."}

    def extra_env_notes(self) -> tuple[str, ...]:
        return ("joint targets for left/right arms (7), hands (6), and waist (3) are expressed in radians.",)

    def _extract_vec(self, obs: dict, key: str, size: int) -> np.ndarray:
        if key in obs:
            arr = _latest(obs[key]).astype(np.float64).reshape(-1)
            if arr.size >= size:
                return arr[:size]
            out = np.zeros(size, dtype=np.float64)
            out[: arr.size] = arr
            return out
        return np.zeros(size, dtype=np.float64)

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        la = self._extract_vec(obs, "state.left_arm", 7)
        lh = self._extract_vec(obs, "state.left_hand", 6)
        ra = self._extract_vec(obs, "state.right_arm", 7)
        rh = self._extract_vec(obs, "state.right_hand", 6)
        wa = self._extract_vec(obs, "state.waist", 3)
        state = {
            "left_arm": {k: round(float(la[i]), 3) + 0.0 for i, k in enumerate(ARM7)},
            "left_hand": {k: round(float(lh[i]), 3) + 0.0 for i, k in enumerate(HAND6)},
            "right_arm": {k: round(float(ra[i]), 3) + 0.0 for i, k in enumerate(ARM7)},
            "right_hand": {k: round(float(rh[i]), 3) + 0.0 for i, k in enumerate(HAND6)},
            "waist": {k: round(float(wa[i]), 3) + 0.0 for i, k in enumerate(WAIST3)},
        }
        frame = None
        for key in ("video.ego_view", "ego_view", "rgb"):
            if key in obs:
                frame = np.ascontiguousarray(_latest(obs[key])[..., :3], dtype=np.uint8)
                break
        if frame is None:
            raise KeyError("No ego_view RGB frame found in RoboCasa Tabletop observation")
        return state, {"ego_view": frame}

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"
        cur = np.concatenate(
            [
                self._extract_vec(obs, "state.left_arm", 7),
                self._extract_vec(obs, "state.left_hand", 6),
                self._extract_vec(obs, "state.right_arm", 7),
                self._extract_vec(obs, "state.right_hand", 6),
                self._extract_vec(obs, "state.waist", 3),
            ]
        )
        delta = np.array(
            [
                *[action["left_arm"][k] for k in ARM7],
                *[action["left_hand"][k] for k in HAND6],
                *[action["right_arm"][k] for k in ARM7],
                *[action["right_hand"][k] for k in HAND6],
                *[action["waist"][k] for k in WAIST3],
            ],
            dtype=np.float64,
        )
        target = cur + delta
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
            wp = (cur + (target - cur) * (idx / n_sub)).astype(np.float32)
            step_out = env.step(wp)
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
