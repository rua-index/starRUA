"""RoboCasa365 (PandaOmron single-arm mobile manipulator) adapter for StarRUA VLM agents."""

import math
from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter

ROBOCASA365_SCHEMA = {
    "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "gripper": ("width",),
    "base": ("x", "y", "yaw"),
    "control_mode": ("arm_mode",),
}


def _latest_array(value: Any) -> np.ndarray:
    """Unwrap optional `(B, T, ...)` or `(T, ...)` wrappers down to the latest single-env observation."""
    arr = np.asarray(value)
    while arr.ndim > 1 and arr.shape[0] == 1 and arr.ndim > 3:
        arr = arr[0]
    if arr.ndim == 4:  # (T, H, W, C) or (B, H, W, C)
        arr = arr[-1]
    elif arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _quat_xyzw_to_euler(quat: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in quat]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=np.float64)


class RoboCasa365Adapter(RUABenchmarkAdapter):
    """PandaOmron 12-DoF adapter (`arm` + `gripper` + `base` + `control_mode`, 3 cameras)."""

    name = "robocasa365"
    action_schema = ROBOCASA365_SCHEMA
    default_max_steps = 500
    default_max_turns = 60
    max_gripper_width_cm = 8.0

    def __init__(
        self,
        *,
        max_pos_step_cm: float = 2.5,
        max_rot_step_rad: float = 0.15,
        max_base_step_cm: float = 5.0,
        max_substeps: int = 16,
    ):
        self.max_pos_step_cm = float(max_pos_step_cm)
        self.max_rot_step_rad = float(max_rot_step_rad)
        self.max_base_step_cm = float(max_base_step_cm)
        self.max_substeps = int(max_substeps)

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {
            "agentview_left": "left fixed kitchen view mounted on the PandaOmron robot.",
            "agentview_right": "right fixed kitchen view mounted on the PandaOmron robot.",
            "eye_in_hand": "wrist-mounted camera on the PandaOmron gripper.",
        }

    def extra_env_notes(self) -> tuple[str, ...]:
        return (
            "control_mode.arm_mode is 1.0 for arm manipulation and -1.0 for mobile base navigation.",
            f"gripper.width is in [0.0, {self.max_gripper_width_cm:.1f}] cm (0.0 closed,"
            f" {self.max_gripper_width_cm:.1f} open).",
        )

    def _extract_state_parts(self, obs: dict):
        eef_pos = _latest_array(obs["state.end_effector_position_relative"]).reshape(-1)[:3] * 100.0
        eef_rot_raw = _latest_array(obs["state.end_effector_rotation_relative"]).reshape(-1)
        eef_euler = _quat_xyzw_to_euler(eef_rot_raw[:4]) if eef_rot_raw.size >= 4 else eef_rot_raw[:3]
        grip_qpos = _latest_array(obs["state.gripper_qpos"]).reshape(-1)
        width_cm = float(
            np.clip(abs(grip_qpos[0] - grip_qpos[1]) * 100.0, 0.0, self.max_gripper_width_cm)
            if grip_qpos.size >= 2
            else np.clip(grip_qpos[0] * 100.0, 0.0, self.max_gripper_width_cm)
        )
        base_pos = _latest_array(obs["state.base_position"]).reshape(-1)[:2] * 100.0
        base_rot_raw = _latest_array(obs["state.base_rotation"]).reshape(-1)
        base_yaw = float(_quat_xyzw_to_euler(base_rot_raw[:4])[2] if base_rot_raw.size >= 4 else base_rot_raw[-1])
        return eef_pos, eef_euler, width_cm, base_pos, base_yaw

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        eef_pos, eef_euler, width_cm, base_pos, base_yaw = self._extract_state_parts(obs)
        state = {
            "arm": {
                "x": round(float(eef_pos[0]), 1) + 0.0,
                "y": round(float(eef_pos[1]), 1) + 0.0,
                "z": round(float(eef_pos[2]), 1) + 0.0,
                "roll": round(float(eef_euler[0]), 2) + 0.0,
                "pitch": round(float(eef_euler[1]), 2) + 0.0,
                "yaw": round(float(eef_euler[2]), 2) + 0.0,
            },
            "gripper": {"width": round(width_cm, 1) + 0.0},
            "base": {
                "x": round(float(base_pos[0]), 1) + 0.0,
                "y": round(float(base_pos[1]), 1) + 0.0,
                "yaw": round(base_yaw, 2) + 0.0,
            },
            "control_mode": {"arm_mode": 1.0},
        }
        views = {}
        key_map = {
            "agentview_left": ("video.robot0_agentview_left", "robot0_agentview_left_image"),
            "agentview_right": ("video.robot0_agentview_right", "robot0_agentview_right_image"),
            "eye_in_hand": ("video.robot0_eye_in_hand", "robot0_eye_in_hand_image"),
        }
        for cam_name, candidates in key_map.items():
            for key in candidates:
                if key in obs:
                    views[cam_name] = np.ascontiguousarray(_latest_array(obs[key]), dtype=np.uint8)
                    break
        if not views:
            raise KeyError("No PandaOmron camera observations found in RoboCasa365 obs dict")
        return state, views

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"

        _, _, cur_width, _, _ = self._extract_state_parts(obs)
        arm = action["arm"]
        base = action["base"]
        delta_pos_cm = np.array([arm["x"], arm["y"], arm["z"]], dtype=np.float64)
        delta_rot = np.array([arm["roll"], arm["pitch"], arm["yaw"]], dtype=np.float64)
        delta_base_cm = np.array([base["x"], base["y"]], dtype=np.float64)
        delta_base_yaw = float(base["yaw"])

        target_width = float(np.clip(cur_width + action["gripper"]["width"], 0.0, self.max_gripper_width_cm))
        # RoboCasa365 action.gripper_close: +1 closes, -1 opens.
        gripper_close = 1.0 if target_width < (0.5 * self.max_gripper_width_cm) else -1.0
        arm_mode = float(action["control_mode"]["arm_mode"])
        control_mode_cmd = 1.0 if arm_mode >= 0.0 else -1.0

        pos_steps = int(math.ceil(float(np.max(np.abs(delta_pos_cm))) / max(self.max_pos_step_cm, 1e-6)))
        rot_steps = int(math.ceil(float(np.max(np.abs(delta_rot))) / max(self.max_rot_step_rad, 1e-6)))
        base_steps = int(math.ceil(float(np.max(np.abs(delta_base_cm))) / max(self.max_base_step_cm, 1e-6)))
        n_sub = max(1, min(remaining_steps, self.max_substeps, max(pos_steps, rot_steps, base_steps)))

        # Action layout matches PandaOmron 12-d vector:
        # eef_pos(3) + eef_rot(3) + gripper_close(1) + base_motion(4: vx, vy, vyaw, torso) + control_mode(1)
        step_eef_pos = np.clip((delta_pos_cm / self.max_pos_step_cm) / n_sub, -1.0, 1.0)
        step_eef_rot = np.clip((delta_rot / self.max_rot_step_rad) / n_sub, -1.0, 1.0)
        step_base_xy = np.clip((delta_base_cm / self.max_base_step_cm) / n_sub, -1.0, 1.0)
        step_base_yaw = float(np.clip((delta_base_yaw / self.max_rot_step_rad) / n_sub, -1.0, 1.0))

        action_vec = np.array(
            [
                step_eef_pos[0],
                step_eef_pos[1],
                step_eef_pos[2],
                step_eef_rot[0],
                step_eef_rot[1],
                step_eef_rot[2],
                gripper_close,
                step_base_xy[0],
                step_base_xy[1],
                step_base_yaw,
                0.0,  # torso delta
                control_mode_cmd,
            ],
            dtype=np.float32,
        )

        steps = 0
        for _ in range(n_sub):
            step_out = env.step(action_vec)
            if len(step_out) == 5:
                obs, _, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                obs, _, done, info = step_out
            steps += 1
            success = False
            if isinstance(info, dict):
                raw_success = info.get("success", False)
                if isinstance(raw_success, (list, tuple, np.ndarray)):
                    success = bool(np.asarray(raw_success).reshape(-1)[0])
                else:
                    success = bool(raw_success)
            if success:
                return obs, steps, True, "success"
            if done:
                return obs, steps, False, "terminated"

        return obs, steps, False, "reached"
