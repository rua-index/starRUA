"""SimplerEnv (ManiSkill2 WidowX / Google Robot) adapter for StarRUA VLM agents."""

import math
from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter

SIMPLER_SCHEMA = {
    "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "gripper": ("width",),
}


def _euler_xyz_to_axangle(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert intrinsic/extrinsic XYZ Euler angles (rad) to an axis-angle 3-vector without external deps."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    sin_half = math.sqrt(x * x + y * y + z * z)
    if sin_half < 1e-9:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(sin_half, max(-1.0, min(1.0, w)))
    return np.array([x, y, z], dtype=np.float64) * (angle / sin_half)


def _quat_wxyz_to_euler(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=np.float64)


class SimplerEnvAdapter(RUABenchmarkAdapter):
    """ManiSkill2 / SimplerEnv 7-DoF EEF adapter (`widowx_bridge` and `google_robot`)."""

    name = "simpler_env"
    action_schema = SIMPLER_SCHEMA
    default_max_steps = 120
    default_max_turns = 40
    max_gripper_width_cm = 8.0

    def __init__(
        self,
        *,
        policy_setup: str = "widowx_bridge",
        max_pos_step_cm: float = 2.0,
        max_rot_step_rad: float = 0.2,
        max_substeps: int = 12,
    ):
        if policy_setup not in {"widowx_bridge", "google_robot"}:
            raise ValueError(f"Unsupported policy_setup {policy_setup!r}. Choose 'widowx_bridge' or 'google_robot'.")
        self.policy_setup = policy_setup
        self.max_pos_step_cm = float(max_pos_step_cm)
        self.max_rot_step_rad = float(max_rot_step_rad)
        self.max_substeps = int(max_substeps)
        self._tracked_width_cm = self.max_gripper_width_cm

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        if self.policy_setup == "google_robot":
            return {"overhead": "an overhead camera mounted on the Google Robot looking down at the tabletop."}
        return {"third_person": "a fixed third-person camera viewing the WidowX arm and tabletop workspace."}

    def extra_env_notes(self) -> tuple[str, ...]:
        return (
            f"robot setup: {self.policy_setup}. gripper width is in [0.0, {self.max_gripper_width_cm:.1f}] cm (0.0"
            f" closed, {self.max_gripper_width_cm:.1f} open).",
        )

    def _extract_image(self, env: Any, obs: dict) -> np.ndarray:
        if "rgb" in obs and isinstance(obs["rgb"], np.ndarray):
            return np.ascontiguousarray(obs["rgb"], dtype=np.uint8)
        if "image" in obs and isinstance(obs["image"], np.ndarray):
            return np.ascontiguousarray(obs["image"], dtype=np.uint8)
        try:
            from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

            return np.ascontiguousarray(get_image_from_maniskill2_obs_dict(env, obs), dtype=np.uint8)
        except Exception as exc:
            raise KeyError("Could not extract RGB image from SimplerEnv observation") from exc

    def _extract_pose(self, obs: dict) -> tuple[np.ndarray, np.ndarray, float]:
        # ManiSkill2 stores TCP pose under obs["extra"]["tcp_pose"] as [x, y, z, qw, qx, qy, qz] (meters + wxyz).
        extra = obs.get("extra") if isinstance(obs, dict) else None
        tcp = extra.get("tcp_pose") if isinstance(extra, dict) else None
        if tcp is not None and len(tcp) >= 7:
            arr = np.asarray(tcp, dtype=np.float64).reshape(-1)
            pos_cm = arr[:3] * 100.0
            euler = _quat_wxyz_to_euler(arr[3:7])
        elif isinstance(obs, dict) and "eef_pos" in obs:
            pos_cm = np.asarray(obs["eef_pos"], dtype=np.float64).reshape(3) * 100.0
            euler = np.asarray(obs.get("eef_euler", np.zeros(3)), dtype=np.float64).reshape(3)
        else:
            pos_cm = np.zeros(3, dtype=np.float64)
            euler = np.zeros(3, dtype=np.float64)

        agent = obs.get("agent") if isinstance(obs, dict) else None
        qpos = agent.get("qpos") if isinstance(agent, dict) else None
        if qpos is not None and len(qpos) >= 2:
            q = np.asarray(qpos, dtype=np.float64).reshape(-1)
            width_cm = float(np.clip(abs(q[-2] - q[-1]) * 100.0, 0.0, self.max_gripper_width_cm))
        elif isinstance(obs, dict) and "gripper_width_cm" in obs:
            width_cm = float(obs["gripper_width_cm"])
        else:
            width_cm = self._tracked_width_cm
        self._tracked_width_cm = width_cm
        return pos_cm, euler, width_cm

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        pos_cm, euler, width_cm = self._extract_pose(obs)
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
        cam_name = next(iter(self.camera_descriptions().keys()))
        return state, {cam_name: self._extract_image(env, obs)}

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"

        arm = action["arm"]
        delta_pos_cm = np.array([arm["x"], arm["y"], arm["z"]], dtype=np.float64)
        delta_rot = np.array([arm["roll"], arm["pitch"], arm["yaw"]], dtype=np.float64)
        _, _, cur_width = self._extract_pose(obs)
        target_width = float(np.clip(cur_width + action["gripper"]["width"], 0.0, self.max_gripper_width_cm))
        self._tracked_width_cm = target_width

        # Split large macroscopic deltas into smooth bounded ManiSkill2 increments.
        pos_steps = int(math.ceil(float(np.max(np.abs(delta_pos_cm))) / max(self.max_pos_step_cm, 1e-6)))
        rot_steps = int(math.ceil(float(np.max(np.abs(delta_rot))) / max(self.max_rot_step_rad, 1e-6)))
        n_sub = max(1, min(remaining_steps, self.max_substeps, max(pos_steps, rot_steps)))

        step_pos_m = (delta_pos_cm / 100.0) / n_sub
        step_rot = delta_rot / n_sub
        step_axangle = _euler_xyz_to_axangle(float(step_rot[0]), float(step_rot[1]), float(step_rot[2]))

        # WidowX: +1 open, -1 close. Google Robot: -1 open, +1 close (relative grip convention).
        is_open = target_width >= (0.5 * self.max_gripper_width_cm)
        if self.policy_setup == "widowx_bridge":
            grip_val = 1.0 if is_open else -1.0
        else:
            grip_val = -1.0 if is_open else 1.0

        low_action = np.concatenate([step_pos_m, step_axangle, [grip_val]]).astype(np.float32)
        steps = 0
        for _ in range(n_sub):
            step_out = env.step(low_action)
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
