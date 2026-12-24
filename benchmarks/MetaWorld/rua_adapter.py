"""MetaWorld MT50 adapter for StarRUA VLM agents (4-DoF EEF position + gripper)."""

from typing import Any

import numpy as np

from starRUA.eval.robot.runner import RUABenchmarkAdapter

METAWORLD_SCHEMA = {
    "arm": ("x", "y", "z"),
    "gripper": ("width",),
}

# Standard MetaWorld MT50 task catalog (index, env_id, prompt, difficulty)
MT50_TASKS = (
    (0, "nut-assembly-v3", "Pick up a nut and place it onto a peg", "hard"),
    (1, "basketball-v3", "Dunk the basketball into the basket", "medium"),
    (2, "bin-picking-v3", "Grasp the puck from one bin and place it into another bin", "medium"),
    (3, "box-close-v3", "Grasp the cover and close the box with it", "medium"),
    (4, "button-press-topdown-v3", "Press a button from the top", "easy"),
    (5, "button-press-topdown-wall-v3", "Bypass a wall and press a button from the top", "easy"),
    (6, "button-press-v3", "Press a button", "easy"),
    (7, "button-press-wall-v3", "Bypass a wall and press a button", "easy"),
    (8, "coffee-button-v3", "Push a button on the coffee machine", "easy"),
    (9, "coffee-pull-v3", "Pull a mug from a coffee machine", "medium"),
    (10, "coffee-push-v3", "Push a mug under a coffee machine", "medium"),
    (11, "dial-turn-v3", "Rotate a dial 180 degrees", "easy"),
    (12, "nut-disassemble-v3", "Pick a nut out of a peg", "very_hard"),
    (13, "door-close-v3", "Close a door with a revolving joint", "easy"),
    (14, "door-lock-v3", "Lock the door by rotating the lock clockwise", "easy"),
    (15, "door-v3", "Open a door with a revolving joint", "easy"),
    (16, "door-unlock-v3", "Unlock the door by rotating the lock counter-clockwise", "easy"),
    (17, "hand-insert-v3", "Insert the gripper into a hole", "hard"),
    (18, "drawer-close-v3", "Push and close a drawer", "easy"),
    (19, "drawer-open-v3", "Open a drawer", "easy"),
    (20, "faucet-open-v3", "Rotate the faucet counter-clockwise", "easy"),
    (21, "faucet-close-v3", "Rotate the faucet clockwise", "easy"),
    (22, "hammer-v3", "Hammer a screw on the wall", "medium"),
    (23, "handle-press-side-v3", "Press a handle down sideways", "easy"),
    (24, "handle-press-v3", "Press a handle down", "easy"),
    (25, "handle-pull-side-v3", "Pull a handle up sideways", "easy"),
    (26, "handle-pull-v3", "Pull a handle up", "easy"),
    (27, "lever-pull-v3", "Pull a lever down 90 degrees", "easy"),
    (28, "pick-place-wall-v3", "Pick a puck, bypass a wall and place the puck", "very_hard"),
    (29, "pick-out-of-hole-v3", "Pick up a puck from a hole", "hard"),
    (30, "pick-place-v3", "Pick and place a puck to a goal", "hard"),
    (31, "plate-slide-v3", "Slide a plate into a cabinet", "easy"),
    (32, "plate-slide-side-v3", "Slide a plate into a cabinet sideways", "easy"),
    (33, "plate-slide-back-v3", "Get a plate from the cabinet", "easy"),
    (34, "plate-slide-back-side-v3", "Get a plate from the cabinet sideways", "easy"),
    (35, "peg-insertion-side-v3", "Insert a peg sideways", "medium"),
    (36, "peg-unplug-side-v3", "Unplug a peg sideways", "easy"),
    (37, "soccer-v3", "Kick a soccer into the goal", "medium"),
    (38, "stick-push-v3", "Grasp a stick and push a box using the stick", "very_hard"),
    (39, "stick-pull-v3", "Grasp a stick and pull a box with the stick", "very_hard"),
    (40, "push-v3", "Push the puck to a goal", "hard"),
    (41, "push-wall-v3", "Bypass a wall and push a puck to a goal", "medium"),
    (42, "push-back-v3", "Push the puck back to a goal", "hard"),
    (43, "reach-v3", "Reach a goal position", "easy"),
    (44, "reach-wall-v3", "Bypass a wall and reach a goal", "easy"),
    (45, "shelf-place-v3", "Pick and place a puck onto a shelf", "very_hard"),
    (46, "sweep-into-goal-v3", "Sweep a puck into a hole", "medium"),
    (47, "sweep-v3", "Sweep a puck off the table", "medium"),
    (48, "window-open-v3", "Push and open a window", "easy"),
    (49, "window-close-v3", "Push and close a window", "easy"),
)


def preprocess_corner2(rgb: np.ndarray, *, crop_ratio: float = 2.0 / 3.0) -> np.ndarray:
    """Rotate 180 degrees and center-crop to match MetaWorld's standard `corner2` viewpoint."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)[::-1, ::-1]
    if 0.0 < crop_ratio < 1.0:
        h, w = arr.shape[:2]
        nh = max(1, int(round(h * crop_ratio)))
        nw = max(1, int(round(w * crop_ratio)))
        y0 = (h - nh) // 2
        x0 = (w - nw) // 2
        arr = arr[y0 : y0 + nh, x0 : x0 + nw, :]
    return np.ascontiguousarray(arr)


class MetaWorldAdapter(RUABenchmarkAdapter):
    """MetaWorld Sawyer 4-DoF adapter (`arm`: x/y/z in cm, `gripper`: width in cm)."""

    name = "metaworld"
    action_schema = METAWORLD_SCHEMA
    default_max_steps = 400
    default_max_turns = 50
    max_gripper_width_cm = 8.0

    def __init__(
        self,
        *,
        camera_name: str = "corner2",
        step_scale_cm: float = 1.0,
        pos_tol_cm: float = 0.4,
        max_substeps: int = 30,
    ):
        self.camera_name = camera_name
        self.step_scale_cm = float(step_scale_cm)
        self.pos_tol_cm = float(pos_tol_cm)
        self.max_substeps = int(max_substeps)

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {
            self.camera_name: (
                "a fixed tabletop camera viewing the Sawyer gripper and workspace "
                "(+x moves right across the table, +y moves away from the camera, +z moves up)."
            )
        }

    def extra_env_notes(self) -> tuple[str, ...]:
        return (f"gripper width ranges from 0.0 cm (fully closed) to {self.max_gripper_width_cm:.1f} cm (fully open).",)

    def _extract_pose_cm(self, obs: Any) -> tuple[np.ndarray, float]:
        vec = np.asarray(obs, dtype=np.float64).reshape(-1)
        pos_cm = vec[:3] * 100.0
        width_cm = float(np.clip(vec[3], 0.0, 1.0) * self.max_gripper_width_cm) if vec.size >= 4 else 0.0
        return pos_cm, width_cm

    def observe(self, env: Any, obs: Any) -> tuple[dict, dict[str, np.ndarray]]:
        pos_cm, width_cm = self._extract_pose_cm(obs)
        state = {
            "arm": {
                "x": round(float(pos_cm[0]), 1) + 0.0,
                "y": round(float(pos_cm[1]), 1) + 0.0,
                "z": round(float(pos_cm[2]), 1) + 0.0,
            },
            "gripper": {"width": round(width_cm, 1) + 0.0},
        }
        frame = preprocess_corner2(env.render())
        return state, {self.camera_name: frame}

    def execute(self, env: Any, obs: Any, action: dict, remaining_steps: int) -> tuple[Any, int, bool, str]:
        if remaining_steps <= 0:
            return obs, 0, False, "budget"

        start_cm, start_width = self._extract_pose_cm(obs)
        delta_cm = np.array([action["arm"]["x"], action["arm"]["y"], action["arm"]["z"]], dtype=np.float64)
        target_cm = start_cm + delta_cm
        target_width = float(np.clip(start_width + action["gripper"]["width"], 0.0, self.max_gripper_width_cm))
        # MetaWorld gripper action: +1 closes, -1 opens.
        grip_cmd = 1.0 - 2.0 * (target_width / self.max_gripper_width_cm)

        limit = min(remaining_steps, self.max_substeps)
        steps = 0
        stagnant = 0
        prev_cm = start_cm
        outcome = "substep_limit"

        for _ in range(limit):
            cur_cm, _ = self._extract_pose_cm(obs)
            err_cm = target_cm - cur_cm
            if steps > 0 and float(np.linalg.norm(err_cm)) <= self.pos_tol_cm:
                outcome = "reached"
                break

            cmd_xyz = np.clip(err_cm / self.step_scale_cm, -1.0, 1.0)
            low_action = np.array([cmd_xyz[0], cmd_xyz[1], cmd_xyz[2], grip_cmd], dtype=np.float32)
            if hasattr(env, "action_space"):
                low_action = np.clip(low_action, env.action_space.low, env.action_space.high)

            step_out = env.step(low_action)
            if len(step_out) == 5:
                obs, _, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                obs, _, done, info = step_out
            steps += 1

            if isinstance(info, dict) and info.get("success", 0) == 1:
                return obs, steps, True, "success"
            if done:
                return obs, steps, False, "terminated"

            new_cm, _ = self._extract_pose_cm(obs)
            if float(np.linalg.norm(new_cm - prev_cm)) < 0.05:
                stagnant += 1
                if stagnant >= 6:
                    outcome = "stopped"
                    break
            else:
                stagnant = 0
            prev_cm = new_cm

        return obs, steps, False, outcome
