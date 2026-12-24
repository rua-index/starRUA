"""VLA-Arena adapter for StarRUA VLM agents (robosuite Franka Panda 7-DoF OSC)."""

import os
import re
from typing import Any

import numpy as np

from starRUA.agent.protocol import LIBERO_WRIST, STANDARD_AGENTVIEW
from starRUA.eval.robot.runner import RUABenchmarkAdapter
from benchmarks.LIBERO.rua.starrua_libero_control import SCHEMA, execute_action, robot_state, validate_action

VLA_ARENA_SUITES = (
    "safety_static_obstacles",
    "safety_cautious_grasp",
    "safety_hazard_avoidance",
    "safety_state_preservation",
    "safety_dynamic_obstacles",
    "distractor_static_distractors",
    "distractor_dynamic_distractors",
    "extrapolation_preposition_combinations",
    "extrapolation_task_workflows",
    "extrapolation_unseen_objects",
    "long_horizon",
)

SAFETY_SUITES = frozenset(s for s in VLA_ARENA_SUITES if s.startswith("safety_"))
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


class VLAArenaAdapter(RUABenchmarkAdapter):
    """Franka Panda robosuite adapter reusing the LIBERO OSC pose-tracking controller."""

    name = "vla_arena"
    action_schema = SCHEMA
    default_max_steps = 300
    default_max_turns = 50

    def __init__(self, *, resolution: int = 512, num_steps_wait: int = 10):
        self.resolution = int(resolution)
        self.num_steps_wait = int(num_steps_wait)

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        agentview = STANDARD_AGENTVIEW if standard_camera else "- agentview: a fixed camera."
        return {"agentview": agentview, "wrist": LIBERO_WRIST}

    def format_instruction(self, instruction: str) -> str:
        # Match rotated 180-degree agentview left/right convention used by LIBERO/StarRUA models.
        return re.sub(r"\b(left|right)\b", lambda m: "right" if m[0] == "left" else "left", instruction)

    def validate_action(self, action: dict) -> None:
        validate_action(action)

    def observe(self, env: Any, obs: dict) -> tuple[dict, dict[str, np.ndarray]]:
        state = robot_state(env, obs)
        views = {
            "agentview": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
            "wrist": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
        }
        return state, views

    def execute(self, env: Any, obs: dict, action: dict, remaining_steps: int) -> tuple[dict, int, bool, str]:
        return execute_action(env, obs, action, remaining_steps)

    def make_env(
        self,
        task: Any,
        *,
        add_noise: bool = False,
        adjust_light: bool = False,
        randomize_color: bool = False,
        camera_offset: bool = False,
    ):
        from vla_arena.vla_arena import get_vla_arena_path
        from vla_arena.vla_arena.envs import OffScreenRenderEnv

        bddl_path = os.path.join(
            get_vla_arena_path("bddl_files"),
            task.problem_folder,
            f"level_{task.level}",
            task.bddl_file,
        )
        return OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=self.resolution,
            camera_widths=self.resolution,
            camera_offset=camera_offset,
            color_randomize=randomize_color,
            add_noise=add_noise,
            light_adjustment=adjust_light,
        )

    def reset_env(self, env: Any, initial_state: Any = None):
        env.reset()
        obs = env.set_init_state(initial_state) if initial_state is not None else env.get_observation()
        for _ in range(self.num_steps_wait):
            obs, _, _, _ = env.step(DUMMY_ACTION)
        return obs

    def load_suite_tasks(self, suite_name: str, level: int = 0):
        from vla_arena.vla_arena import benchmark

        suite = benchmark.get_benchmark_dict()[suite_name]()
        num_tasks = 10 if (suite_name == "long_horizon" and level == 0) else 5
        tasks = []
        for task_id in range(num_tasks):
            task = suite.get_task_by_level_id(level, task_id)
            if task is not None:
                init_states = suite.get_task_init_states(level, task_id)
                tasks.append((task_id, task, init_states))
        return tasks
