"""Benchmark-agnostic turn-level closed-loop runner for StarRUA VLM agents."""

from collections import Counter
from collections.abc import Mapping, Sequence
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from starRUA.agent.protocol import validate_action_schema


def repo_root() -> Path:
    """Return the StarRUA repository root containing `starRUA/` and `benchmarks/`."""
    return Path(__file__).resolve().parents[3]


def load_benchmark_module(rel_path: str | Path, *, module_name: str | None = None):
    """Load a Python module from `benchmarks/<rel_path>` by file path (supports hyphenated dirs)."""
    path = Path(rel_path)
    if not path.is_absolute():
        path = repo_root() / "benchmarks" / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark module not found: {path}")

    if module_name is None:
        slug = str(path.relative_to(repo_root())).replace("/", "_").replace("-", "_").removesuffix(".py")
        module_name = f"_starrua_bench_{slug}"
    if module_name in sys.modules:
        return sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class RUABenchmarkAdapter:
    """Thin environment adapter connecting a simulator to an OpenAI-compatible VLM policy.

    Subclasses keep all simulator-specific imports lazy inside methods so adapters can be
    imported, validated, and mock-tested on machines without GPU or simulator installations.
    """

    name: str = "base"
    action_schema: Mapping[str, Sequence[str]] = {}
    default_max_steps: int = 300
    default_max_turns: int = 50

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        raise NotImplementedError

    def extra_env_notes(self) -> tuple[str, ...]:
        return ()

    def format_instruction(self, instruction: str) -> str:
        return instruction

    def validate_action(self, action: dict) -> None:
        validate_action_schema(action, self.action_schema)

    def observe(self, env: Any, obs: Any) -> tuple[dict, dict[str, Any]]:
        """Extract `(state_dict, {camera_name: rgb_image})` from the current simulator state."""
        raise NotImplementedError

    def execute(
        self,
        env: Any,
        obs: Any,
        action: dict,
        remaining_steps: int,
    ) -> tuple[Any, int, bool, str]:
        """Execute one high-level JSON action via low-level steps.

        Returns:
            `(next_obs, native_steps_used, success, outcome_label)`
        """
        raise NotImplementedError


def run_rua_episode(
    adapter: RUABenchmarkAdapter,
    env: Any,
    initial_obs: Any,
    instruction: str,
    predict,
    *,
    max_steps: int | None = None,
    max_turns: int | None = None,
    standard_camera: bool = True,
) -> dict:
    """Run one multi-turn RUA episode using any `RUABenchmarkAdapter` and `predict` callable."""
    step_budget = adapter.default_max_steps if max_steps is None else int(max_steps)
    turn_budget = adapter.default_max_turns if max_turns is None else int(max_turns)
    prompt_instruction = adapter.format_instruction(instruction)
    cam_descriptions = adapter.camera_descriptions(standard_camera=standard_camera)
    env_notes = adapter.extra_env_notes()

    obs = initial_obs
    turns: list[dict] = []
    steps = 0
    success = False
    stop = "turn_limit"

    for turn in range(turn_budget):
        state, views = adapter.observe(env, obs)
        if turn == 0:
            result = predict(
                state,
                views,
                prompt_instruction,
                standard_camera=standard_camera,
                camera_descriptions=cam_descriptions,
                extra_env_notes=env_notes,
            )
        else:
            result = predict(state, views, None)

        entry = {"state": state, **result}
        turns.append(entry)
        if "stop_reason" in result:
            stop = result["stop_reason"]
            break

        obs, count, success, outcome = adapter.execute(env, obs, result["action"], step_budget - steps)
        steps += count
        entry.update(native_steps=count, outcome=outcome)
        if success:
            stop = "success"
            break
        if steps >= step_budget:
            stop = "step_limit"
            break

    return {
        "benchmark": adapter.name,
        "instruction": prompt_instruction,
        "standard_camera": bool(standard_camera),
        "success": bool(success),
        "stop_reason": stop,
        "native_steps": steps,
        "turns": turns,
    }


def append_episode_record(run_dir: Path, record: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "episodes.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def write_summary(
    run_dir: Path,
    records: Sequence[dict],
    *,
    benchmark: str,
    model: str,
    base_url: str | None = None,
    group_key: str = "suite",
    extra: Mapping[str, Any] | None = None,
) -> dict:
    """Aggregate episode outcomes and write `summary.json` matching `eval_libero.py`."""
    total = len(records)
    successes = sum(1 for r in records if r.get("success"))
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        key = str(rec.get(group_key, "default"))
        grouped.setdefault(key, []).append(rec)

    by_group = {
        key: {
            "successes": sum(1 for r in items if r.get("success")),
            "trials": len(items),
            "success_rate": sum(1 for r in items if r.get("success")) / max(1, len(items)),
        }
        for key, items in sorted(grouped.items())
    }
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "model": model,
        "base_url": base_url,
        "successes": successes,
        "trials": total,
        "success_rate": successes / max(1, total),
        f"by_{group_key}": by_group,
        "stop_reasons": dict(Counter(r.get("stop_reason", "unknown") for r in records)),
    }
    if extra:
        summary.update(extra)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
