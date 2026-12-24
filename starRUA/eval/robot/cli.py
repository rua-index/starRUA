"""Unified CLI to evaluate any OpenAI-compatible VLM service across StarRUA robot adapters."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from starRUA.agent.client import list_service_models, open_vlm_service_policy
from starRUA.eval.robot.runner import (
    append_episode_record,
    load_benchmark_module,
    run_rua_episode,
    write_summary,
)

# Maps CLI benchmark name -> (adapter module path under benchmarks/, adapter class name).
BENCHMARK_ADAPTERS: dict[str, tuple[str, str]] = {
    "vla_arena": ("VLA-Arena/rua_adapter.py", "VLAArenaAdapter"),
    "metaworld": ("MetaWorld/rua_adapter.py", "MetaWorldAdapter"),
    "simpler_env": ("SimplerEnv/rua_adapter.py", "SimplerEnvAdapter"),
    "calvin": ("calvin/rua_adapter.py", "CalvinAdapter"),
    "robocasa365": ("Robocasa_365/rua_adapter.py", "RoboCasa365Adapter"),
    "robotwin": ("Robotwin/rua_adapter.py", "RoboTwinAdapter"),
    "domino": ("DOMINO/rua_adapter.py", "DominoAdapter"),
    "robodojo": ("RoboDojo/rua_adapter.py", "RoboDojoAdapter"),
    "behavior": ("Behavior/rua_adapter.py", "BehaviorAdapter"),
    "robocasa_tabletop": ("Robocasa_tabletop/rua_adapter.py", "RoboCasaTabletopAdapter"),
    "simple": ("SIMPLE/rua_adapter.py", "SimpleHumanoidAdapter"),
    "humano": ("HUMANO/rua_adapter.py", "HumanoAdapter"),
    "evodexbench": ("EvoDexBench/rua_adapter.py", "EvoDexBenchAdapter"),
    "vln_ce": ("VLN-CE/rua_adapter.py", "VLNCeAdapter"),
}


def load_adapter(name: str, **kwargs):
    if name not in BENCHMARK_ADAPTERS:
        raise ValueError(f"Unknown benchmark {name!r}. Choose from {sorted(BENCHMARK_ADAPTERS)}.")
    rel_path, cls_name = BENCHMARK_ADAPTERS[name]
    module = load_benchmark_module(rel_path)
    return getattr(module, cls_name)(**kwargs), module


class _DummyEnv:
    """Pure-Python synthetic environment for testing VLM prompt/action flow without a simulator."""

    def __init__(self, benchmark: str):
        self.benchmark = benchmark
        self.steps = 0
        self.pos = np.array([0.0, 0.0, 0.2], dtype=np.float64)
        self.euler = np.zeros(3, dtype=np.float64)
        self.gripper = 0.08
        self.base_pos = np.zeros(3, dtype=np.float64)
        self.action_space = type(
            "Box", (), {"low": -np.ones(4, dtype=np.float32), "high": np.ones(4, dtype=np.float32)}
        )()

    def _frame(self, color: tuple[int, int, int]) -> np.ndarray:
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[:, :] = color
        return frame

    def render(self) -> np.ndarray:
        return self._frame((40, 120, 200))

    def initial_obs(self) -> Any:
        if self.benchmark == "metaworld":
            return np.array([self.pos[0], self.pos[1], self.pos[2], self.gripper / 0.08], dtype=np.float64)
        if self.benchmark == "simpler_env":
            return {
                "rgb": self._frame((60, 140, 80)),
                "extra": {"tcp_pose": np.array([*self.pos, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)},
                "agent": {"qpos": np.array([self.gripper / 2.0, -self.gripper / 2.0], dtype=np.float64)},
            }
        if self.benchmark == "calvin":
            robot_obs = np.zeros(15, dtype=np.float64)
            robot_obs[0:3] = self.pos
            robot_obs[3:6] = self.euler
            robot_obs[6] = self.gripper
            return {
                "robot_obs": robot_obs,
                "rgb_obs": {"rgb_static": self._frame((100, 90, 180)), "rgb_gripper": self._frame((180, 90, 100))},
            }
        if self.benchmark == "robocasa365":
            return {
                "state.base_position": self.base_pos.copy(),
                "state.base_rotation": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                "state.end_effector_position_relative": self.pos.copy(),
                "state.end_effector_rotation_relative": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                "state.gripper_qpos": np.array([self.gripper / 2.0, -self.gripper / 2.0], dtype=np.float64),
                "video.robot0_agentview_left": self._frame((50, 100, 150)),
                "video.robot0_agentview_right": self._frame((150, 100, 50)),
                "video.robot0_eye_in_hand": self._frame((100, 150, 50)),
            }
        if self.benchmark in {"robotwin", "domino", "robodojo"}:
            return {
                "qpos": np.zeros(14, dtype=np.float64),
                "head_camera": self._frame((60, 90, 180)),
                "left_camera": self._frame((90, 180, 60)),
                "right_camera": self._frame((180, 90, 60)),
            }
        if self.benchmark == "behavior":
            return {
                "robot_r1::proprio": np.zeros(23, dtype=np.float64),
                "robot_r1:zed_link:head::rgb": self._frame((80, 120, 160)),
                "robot_r1:left_wrist::rgb": self._frame((120, 160, 80)),
                "robot_r1:right_wrist::rgb": self._frame((160, 80, 120)),
            }
        if self.benchmark == "robocasa_tabletop":
            return {
                "state.left_arm": np.zeros(7, dtype=np.float64),
                "state.left_hand": np.zeros(6, dtype=np.float64),
                "state.right_arm": np.zeros(7, dtype=np.float64),
                "state.right_hand": np.zeros(6, dtype=np.float64),
                "state.waist": np.zeros(3, dtype=np.float64),
                "video.ego_view": self._frame((100, 130, 170)),
            }
        if self.benchmark in {"simple", "humano"}:
            return {"state": np.zeros(20, dtype=np.float64), "ego": self._frame((110, 140, 90))}
        if self.benchmark == "evodexbench":
            return {
                "state": np.zeros(12, dtype=np.float64),
                "front": self._frame((130, 90, 150)),
                "wrist": self._frame((90, 150, 130)),
            }
        if self.benchmark == "vln_ce":
            return {
                "gps": np.array([self.steps * 0.25, 0.0], dtype=np.float64),
                "compass": np.array([0.0], dtype=np.float64),
                "rgb": self._frame((140, 120, 100)),
            }
        # vla_arena / robosuite-like fallback
        return {
            "agentview_image": self._frame((70, 70, 160)),
            "robot0_eye_in_hand_image": self._frame((160, 70, 70)),
            "robot0_eef_pos": self.pos.copy(),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_gripper_qpos": np.array([self.gripper / 2.0, -self.gripper / 2.0], dtype=np.float64),
        }

    def step(self, action):
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        self.steps += 1
        if arr.size >= 3:
            self.pos += arr[:3] * 0.01
        if self.benchmark == "metaworld":
            return self.initial_obs(), 0.0, False, False, {"success": int(self.steps >= 3)}
        return self.initial_obs(), 0.0, False, {"success": bool(self.steps >= 3)}


def _run_metaworld(args, adapter, adapter_mod, predict) -> list[dict]:
    import gymnasium as gym
    import metaworld  # noqa: F401

    selected_levels = {s.strip().lower() for s in (args.suite or "easy,medium,hard,very_hard").split(",") if s.strip()}
    tasks = [t for t in adapter_mod.MT50_TASKS if t[3] in selected_levels]
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]

    envs = gym.make_vec(
        "Meta-World/MT50",
        vector_strategy="sync",
        seed=args.seed,
        render_mode="rgb_array",
        camera_name=adapter.camera_name,
    )
    records = []
    try:
        for task_idx, slug, prompt, level in tasks:
            sub_env = envs.envs[task_idx]
            for trial_id in range(args.episodes_per_task):
                obs, _ = sub_env.reset(seed=args.seed + trial_id)
                record = run_rua_episode(
                    adapter,
                    sub_env,
                    obs,
                    prompt,
                    predict,
                    max_steps=args.max_steps,
                    max_turns=args.max_turns,
                )
                record.update(suite=level, task_id=task_idx, task=slug, trial_id=trial_id)
                append_episode_record(args.run, record)
                records.append(record)
    finally:
        envs.close()
    return records


def _run_vla_arena(args, adapter, adapter_mod, predict) -> list[dict]:
    suites = (
        list(adapter_mod.VLA_ARENA_SUITES) if args.suite in (None, "all") else [s.strip() for s in args.suite.split(",")]
    )
    records = []
    for suite_name in suites:
        tasks = adapter.load_suite_tasks(suite_name, level=args.level)
        if args.max_tasks:
            tasks = tasks[: args.max_tasks]
        for task_id, task, init_states in tasks:
            env = adapter.make_env(task)
            try:
                num_trials = (
                    min(args.episodes_per_task, len(init_states)) if init_states is not None else args.episodes_per_task
                )
                for trial_id in range(num_trials):
                    state = init_states[trial_id] if init_states is not None else None
                    obs = adapter.reset_env(env, state)
                    record = run_rua_episode(
                        adapter,
                        env,
                        obs,
                        task.language,
                        predict,
                        max_steps=args.max_steps or (600 if suite_name == "long_horizon" and args.level >= 1 else 300),
                        max_turns=args.max_turns,
                    )
                    record.update(suite=suite_name, level=args.level, task_id=task_id, trial_id=trial_id)
                    append_episode_record(args.run, record)
                    records.append(record)
            finally:
                env.close()
    return records


def _run_robocasa365(args, adapter, predict) -> list[dict]:
    import gymnasium as gym
    import robocasa  # noqa: F401
    import robocasa.wrappers.gym_wrapper  # noqa: F401

    env_name = args.suite or "robocasa/OpenDrawer"
    env = gym.make(env_name, enable_render=True, split="target")
    records = []
    try:
        for trial_id in range(args.episodes_per_task):
            obs, _ = env.reset(seed=args.seed + trial_id)
            instruction = obs.get("annotation.human.task_description", env_name.split("/")[-1])
            if isinstance(instruction, (list, tuple)):
                instruction = instruction[0]
            record = run_rua_episode(
                adapter,
                env,
                obs,
                str(instruction),
                predict,
                max_steps=args.max_steps,
                max_turns=args.max_turns,
            )
            record.update(suite=env_name, trial_id=trial_id)
            append_episode_record(args.run, record)
            records.append(record)
    finally:
        env.close()
    return records


def _run_simpler_env(args, adapter, predict) -> list[dict]:
    import simpler_env

    task_name = args.suite or "widowx_spoon_on_towel"
    env = simpler_env.make(task_name)
    records = []
    try:
        for trial_id in range(args.episodes_per_task):
            obs, _ = env.reset(seed=args.seed + trial_id)
            instruction = env.get_language_instruction()
            record = run_rua_episode(
                adapter,
                env,
                obs,
                str(instruction),
                predict,
                max_steps=args.max_steps,
                max_turns=args.max_turns,
            )
            record.update(suite=task_name, trial_id=trial_id)
            append_episode_record(args.run, record)
            records.append(record)
    finally:
        env.close()
    return records


def _run_calvin(args, adapter, adapter_mod, predict) -> list[dict]:
    from calvin_agent.evaluation.utils import get_env_state_for_initial_condition

    if not args.dataset_path or not args.calvin_conf_path or not args.eval_sequences_path:
        raise SystemExit("CALVIN requires --dataset-path, --calvin-conf-path, and --eval-sequences-path")
    env = adapter_mod.make_env(args.dataset_path)
    val_annotations, task_oracle = adapter_mod.load_lang_task(args.calvin_conf_path)
    sequences = json.loads(Path(args.eval_sequences_path).read_text(encoding="utf-8"))
    if args.max_tasks:
        sequences = sequences[: args.max_tasks]

    records = []
    for seq_idx, (initial_state, eval_sequence) in enumerate(sequences):
        robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
        env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
        obs = env.get_obs()
        completed = 0
        for step_idx, subtask in enumerate(eval_sequence):
            adapter.task_oracle = task_oracle
            adapter.start_info = env.get_info()
            adapter.subtask = subtask
            instruction = val_annotations[subtask][0]
            record = run_rua_episode(
                adapter,
                env,
                obs,
                instruction,
                predict,
                max_steps=args.max_steps,
                max_turns=args.max_turns,
            )
            record.update(suite="calvin", sequence_id=seq_idx, chain_step=step_idx, subtask=subtask)
            append_episode_record(args.run, record)
            records.append(record)
            if not record["success"]:
                break
            completed += 1
            obs = env.get_obs()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=sorted(BENCHMARK_ADAPTERS))
    parser.add_argument(
        "--base-url",
        default=os.environ.get("VLM_BASE_URL"),
        help="OpenAI-compatible VLM service URL (e.g. http://127.0.0.1:8000/v1)",
    )
    parser.add_argument("--model", default=os.environ.get("MODEL"), help="Served model name on the VLM endpoint")
    parser.add_argument("--api-key", default=os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    parser.add_argument(
        "--run", type=Path, default=os.environ.get("RUN"), help="Output directory for episodes & summary"
    )
    parser.add_argument("--suite", help="Suite, task name, or difficulty bucket depending on benchmark")
    parser.add_argument("--level", type=int, default=0, help="Difficulty level (VLA-Arena)")
    parser.add_argument("--policy-setup", default="widowx_bridge", choices=("widowx_bridge", "google_robot"))
    parser.add_argument("--episodes-per-task", type=int, default=1)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--image-format", choices=("jpeg", "png"), default="jpeg")
    parser.add_argument("--check-service", action="store_true", help="Query /v1/models before starting evaluation")
    parser.add_argument(
        "--dry-run-dummy", action="store_true", help="Run 1 synthetic episode without installing simulator"
    )
    parser.add_argument("--dataset-path", help="Dataset directory (CALVIN)")
    parser.add_argument("--calvin-conf-path", help="CALVIN hydra config directory")
    parser.add_argument("--eval-sequences-path", help="CALVIN eval_sequences.json path")
    args = parser.parse_args()

    if not args.base_url:
        parser.error("Set VLM_BASE_URL or pass --base-url (e.g. http://127.0.0.1:8000/v1)")
    if args.run is None:
        parser.error("Set RUN or pass --run")

    if args.check_service or not args.model:
        models = list_service_models(args.base_url, api_key=args.api_key, timeout=min(args.timeout, 15.0))
        if not args.model:
            if not models:
                parser.error("No model specified and /v1/models returned an empty list")
            args.model = models[0]
        elif models and args.model not in models:
            print(f"[StarRUA] Warning: model {args.model!r} not in /v1/models ({models})")

    adapter_kwargs = {"policy_setup": args.policy_setup} if args.benchmark == "simpler_env" else {}
    adapter, adapter_mod = load_adapter(args.benchmark, **adapter_kwargs)
    cam_descriptions = adapter.camera_descriptions()
    env_notes = adapter.extra_env_notes()

    with open_vlm_service_policy(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        max_new_tokens=args.max_new_tokens,
        sample=args.sample,
        seed=args.seed,
        timeout=args.timeout,
        image_format=args.image_format,
        validator=adapter.validate_action,
        camera_descriptions=cam_descriptions,
        extra_env_notes=env_notes,
    ) as predict:
        if args.dry_run_dummy:
            if args.benchmark == "vla_arena":
                raise SystemExit("--dry-run-dummy is supported for metaworld, simpler_env, calvin, robocasa365")
            env = _DummyEnv(args.benchmark)
            record = run_rua_episode(
                adapter,
                env,
                env.initial_obs(),
                "move the gripper forward and grasp the target object",
                predict,
                max_steps=args.max_steps or 10,
                max_turns=args.max_turns or 2,
            )
            record.update(suite="dummy", trial_id=0)
            append_episode_record(args.run, record)
            records = [record]
        elif args.benchmark == "metaworld":
            records = _run_metaworld(args, adapter, adapter_mod, predict)
        elif args.benchmark == "vla_arena":
            records = _run_vla_arena(args, adapter, adapter_mod, predict)
        elif args.benchmark == "simpler_env":
            records = _run_simpler_env(args, adapter, predict)
        elif args.benchmark == "calvin":
            records = _run_calvin(args, adapter, adapter_mod, predict)
        elif args.benchmark == "robocasa365":
            records = _run_robocasa365(args, adapter, predict)
        else:
            raise SystemExit(
                f"Direct simulator launcher for {args.benchmark!r} requires its native runtime or starRoboEval. "
                "Run with --dry-run-dummy to verify VLM integration, pass a simulator env into "
                "run_rua_episode(adapter, env, ...), or connect to starRoboEval via "
                f"`bash starRUA/eval/robot/eval_robot_tasks.sh starroboeval --benchmark {args.benchmark} ...`."
            )

    summary = write_summary(
        args.run,
        records,
        benchmark=args.benchmark,
        model=args.model,
        base_url=args.base_url,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
