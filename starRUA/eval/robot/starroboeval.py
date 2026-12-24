"""Bridge any StarRUA OpenAI-compatible VLM service (vLLM / SGLang / API) to starVLA/starRoboEval.

Implements the ``benchkit.interfaces.Policy`` protocol from https://github.com/starVLA/starRoboEval
so a StarRUA model can be evaluated across all 14 isolated starRoboEval benchmark services without
duplicating simulator runtimes.

Usage (with starRoboEval installed / on PYTHONPATH and a running ``rsi-bench serve``):

    export RSI_SIM_SERVER_TOKEN=<token>
    export VLM_BASE_URL=http://127.0.0.1:8000/v1
    export MODEL=Qwen3.5-9B
    python -m starRUA.eval.robot.starroboeval \\
        --sim-server http://127.0.0.1:8765 \\
        --benchmark libero \\
        --seed 7 --episodes 5 \\
        --output-dir ./results/starroboeval --run-id starrua-libero
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from starRUA.agent.client import OpenAIVLMPolicy, _encode_image_data_url, _extract_response_text, list_service_models
from starRUA.agent.protocol import InvalidResponse, PolicyContextLimit, parse_action


def _resize_frame(frame: Any, max_edge: int) -> Any:
    if max_edge <= 0:
        return frame
    from PIL import Image

    image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
    width, height = image.size
    longest = max(width, height)
    if longest <= max_edge:
        return image
    scale = max_edge / float(longest)
    return image.resize(
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))), Image.Resampling.BICUBIC
    )


def _format_action_spec(action_spec: Any) -> dict[str, Any]:
    spec = {
        "mode": getattr(action_spec, "mode", "continuous"),
        "size": int(action_spec.size),
    }
    for field in ("names", "low", "high", "control_hz", "frame", "rotation", "gripper"):
        val = getattr(action_spec, field, None)
        if val is not None and val != ():
            spec[field] = list(val) if isinstance(val, tuple) else val
    return spec


def _format_observation_spec(obs_spec: Any) -> dict[str, Any]:
    return {
        "cameras": list(getattr(obs_spec, "cameras", ()) or ()),
        "state_names": list(getattr(obs_spec, "state_names", ()) or ()),
        "modalities": list(getattr(obs_spec, "modalities", ()) or ()),
    }


def _build_starroboeval_system_prompt(context: Any, max_chunk_length: int) -> str:
    action_spec = _format_action_spec(context.action_spec)
    obs_spec = _format_observation_spec(context.observation_spec)
    return (
        "You are an autonomous robot-use agent controlling one robot episode through a benchmark service.\nInspect the"
        " declared observation_spec and action_spec carefully before choosing actions; do not assume units, coordinate"
        " frames, camera conventions, or gripper sign from another benchmark.\n\n## OBSERVATION"
        f" SPEC\n{json.dumps(obs_spec, indent=2)}\n\n## ACTION SPEC\n{json.dumps(action_spec, indent=2)}\n\n## EXECUTION"
        f" BUDGET\n- max_steps: {context.max_steps}\n- max_chunk_length per turn: {max_chunk_length}\n\n## RESPONSE"
        ' FORMAT\nEnd your response with exactly one fenced json block and nothing after it:\n```json\n{"actions":'
        ' [[...]], "reason": "<brief rationale>", "stop_reason": null}\n```\n- `actions` must contain between 1'
        f" and {max_chunk_length} numeric vectors, each of length {action_spec['size']}.\n- Set `stop_reason` to a short"
        " string (and `actions` to `[]`) only if you intentionally stop the episode.\n\n##"
        f" TASK\n{context.episode.instruction}\n"
    )


def _validate_starroboeval_payload(payload: Any, *, action_size: int, max_chunk_length: int) -> None:
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object with keys 'actions', 'reason', and optional 'stop_reason'")
    stop_reason = payload.get("stop_reason")
    actions = payload.get("actions")
    if stop_reason is not None and not isinstance(stop_reason, str):
        raise ValueError("'stop_reason' must be null or a string")
    if stop_reason is not None:
        if actions not in (None, []):
            raise ValueError("When 'stop_reason' is set, 'actions' must be empty")
        return
    if not isinstance(actions, list) or not (1 <= len(actions) <= max_chunk_length):
        raise ValueError(f"'actions' must be a list of 1..{max_chunk_length} numeric vectors")
    for idx, row in enumerate(actions):
        if not isinstance(row, list) or len(row) != action_size:
            raise ValueError(f"actions[{idx}] must have length {action_size}")
        for j, val in enumerate(row):
            if type(val) not in (int, float) or not math.isfinite(val):
                raise ValueError(f"actions[{idx}][{j}] must be a finite number")


class StarRoboEvalVLMPolicy:
    """``benchkit.interfaces.Policy`` implementation backed by an OpenAI-compatible VLM service."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        max_new_tokens: int = 4096,
        max_chunk_length: int = 5,
        sample: bool = False,
        temperature: float | None = None,
        top_p: float = 0.95,
        seed: int | None = 7,
        timeout: float = 180.0,
        image_format: str = "jpeg",
        image_max_edge: int = 512,
        clip_to_bounds: bool = True,
    ):
        if max_chunk_length < 1:
            raise ValueError("max_chunk_length must be positive")
        self.base_url = base_url
        self.model = model
        self.max_chunk_length = int(max_chunk_length)
        self.image_max_edge = int(image_max_edge)
        self.clip_to_bounds = bool(clip_to_bounds)
        self._client = OpenAIVLMPolicy(
            base_url=base_url,
            model=model,
            api_key=api_key,
            max_new_tokens=max_new_tokens,
            sample=sample,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            timeout=timeout,
            image_format=image_format,
        )
        self._context: Any = None
        self._messages: list[dict] = []
        self._pending_feedback: list[str] = []

    @property
    def descriptor(self):
        from benchkit.contracts import PolicyDescriptor

        return PolicyDescriptor(
            name="starrua_vlm",
            kind="vlm_service",
            model=self.model,
            provider="openai_compatible",
            version="0.2.0",
            parameters={
                "base_url": self.base_url,
                "max_chunk_length": self.max_chunk_length,
                "max_new_tokens": self._client.max_new_tokens,
                "sample": self._client.sample,
                "image_max_edge": self.image_max_edge,
            },
        )

    def compatibility_errors(self, observation_spec: Any, action_spec: Any) -> Sequence[str]:
        errors: list[str] = []
        if getattr(action_spec, "size", 0) < 1:
            errors.append("action_spec.size must be positive")
        return tuple(errors)

    def _effective_chunk_cap(self) -> int:
        replan = getattr(self._context, "replan_interval", None)
        if replan is not None and replan > 0:
            return min(self.max_chunk_length, int(replan))
        return self.max_chunk_length

    def start_episode(self, context: Any) -> None:
        self._context = context
        self._pending_feedback = []
        prompt = _build_starroboeval_system_prompt(context, self._effective_chunk_cap())
        self._messages = [{"role": "system", "content": prompt}]

    def observe_execution(self, feedback: Any) -> None:
        self._pending_feedback.append(
            f"Executed {feedback.executed_steps} controls "
            f"(total environment_steps={feedback.environment_steps}, policy_calls={feedback.policy_calls})."
        )

    def observe_rejection(self, rejection: Any) -> None:
        reason = getattr(rejection, "message", None) or getattr(rejection, "reason", None) or str(rejection)
        self._pending_feedback.append(f"Previous action was rejected by the service: {reason}. Revise and retry.")

    def _clip_action_row(self, row: Sequence[float]) -> tuple[float, ...]:
        values = [float(v) for v in row]
        if not self.clip_to_bounds or self._context is None:
            return tuple(values)
        low = getattr(self._context.action_spec, "low", None)
        high = getattr(self._context.action_spec, "high", None)
        if low is not None:
            values = [max(float(lo), v) for lo, v in zip(low, values)]
        if high is not None:
            values = [min(float(hi), v) for hi, v in zip(high, values)]
        return tuple(values)

    def _build_user_blocks(self, observation: Any) -> list[dict]:
        state_payload: dict[str, Any] = {"step": int(getattr(observation, "step", 0))}
        state = getattr(observation, "state", None)
        if state is not None:
            names = getattr(self._context.observation_spec, "state_names", ()) if self._context else ()
            if names and len(names) == len(state):
                state_payload["state"] = {k: round(float(v), 4) for k, v in zip(names, state)}
            else:
                state_payload["state"] = [round(float(v), 4) for v in state]
        ctrl_fb = getattr(observation, "control_feedback", None)
        if ctrl_fb:
            state_payload["control_feedback"] = ctrl_fb

        lines = [json.dumps(state_payload, allow_nan=False)]
        if self._pending_feedback:
            lines.extend(self._pending_feedback)
            self._pending_feedback = []
        lines.append("Return one fenced json block with `actions`, `reason`, and `stop_reason`.")
        blocks: list[dict] = [{"type": "text", "text": "\n".join(lines)}]

        images: Mapping[str, Any] = getattr(observation, "images", None) or {}
        for cam_name, frame in images.items():
            resized = _resize_frame(frame, self.image_max_edge)
            url = _encode_image_data_url(resized, image_format=self._client.image_format)
            blocks.append({"type": "text", "text": f"[{cam_name}]"})
            blocks.append({"type": "image_url", "image_url": {"url": url}})
        return blocks

    def act(self, observation: Any):
        from benchkit.contracts import ActionChunk, PolicyDecision, Usage

        if self._context is None or not self._messages:
            raise RuntimeError("Call start_episode(context) before act(observation)")

        self._messages.append({"role": "user", "content": self._build_user_blocks(observation)})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages,
            "max_tokens": self._client.max_new_tokens,
            "temperature": self._client.temperature,
        }
        if self._client.sample:
            payload["top_p"] = self._client.top_p
        if self._client.seed is not None:
            payload["seed"] = self._client.seed
        if self._client.stop:
            payload["stop"] = self._client.stop

        t0 = time.monotonic()
        try:
            body = self._client._post_completion(payload)
        except PolicyContextLimit as exc:
            return PolicyDecision(stop=True, stop_reason="context_limit", note=str(exc))
        latency = time.monotonic() - t0

        token_usage = body.get("usage") or {}
        usage = Usage(
            calls=1,
            input_tokens=token_usage.get("prompt_tokens"),
            output_tokens=token_usage.get("completion_tokens"),
            latency_s=latency,
        )

        choices = body.get("choices") or []
        if not choices:
            return PolicyDecision(
                stop=True, stop_reason="empty_response", note="VLM service returned no choices", usage=usage
            )
        response = _extract_response_text(choices[0])

        action_size = int(self._context.action_spec.size)
        chunk_cap = self._effective_chunk_cap()
        try:
            parsed = parse_action(
                response,
                validator=lambda p: _validate_starroboeval_payload(
                    p, action_size=action_size, max_chunk_length=chunk_cap
                ),
            )
        except InvalidResponse as exc:
            return PolicyDecision(stop=True, stop_reason=exc.stop_reason, note=str(exc), usage=usage)

        self._messages.append({"role": "assistant", "content": response})
        reason = str(parsed.get("reason") or "")
        if parsed.get("stop_reason") is not None:
            return PolicyDecision(stop=True, stop_reason=str(parsed["stop_reason"]), note=reason, usage=usage)

        steps = tuple(self._clip_action_row(row) for row in parsed["actions"])
        return PolicyDecision(action=ActionChunk(steps=steps), note=reason, usage=usage)

    def end_episode(self) -> None:
        self._messages = []
        self._pending_feedback = []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sim-server", required=True, help="starRoboEval benchmark service URL (e.g. http://127.0.0.1:8765)"
    )
    parser.add_argument(
        "--token-env", default="RSI_SIM_SERVER_TOKEN", help="Env var holding the sim server bearer token"
    )
    parser.add_argument("--sim-server-timeout", type=float, default=1200.0)
    parser.add_argument("--benchmark", required=True, help="Expected benchmark ID advertised by the sim server")
    parser.add_argument("--base-url", default=os.environ.get("VLM_BASE_URL"), help="OpenAI-compatible VLM service URL")
    parser.add_argument("--model", default=os.environ.get("MODEL"), help="Served model name on the VLM endpoint")
    parser.add_argument("--api-key", default=os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-policy-calls", type=int, default=None)
    parser.add_argument("--max-chunk-length", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--image-max-edge", type=int, default=512)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    if not args.base_url:
        parser.error("Set VLM_BASE_URL or pass --base-url")
    if not args.model:
        models = list_service_models(args.base_url, api_key=args.api_key)
        if not models:
            parser.error("Set MODEL or pass --model (/v1/models returned no models)")
        args.model = models[0]

    token = os.environ.get(args.token_env)
    if not token:
        parser.error(f"Environment variable {args.token_env} must be set to the starRoboEval server token")

    try:
        from benchkit.driver.runner import EvaluationRunner, RunRequest
        from benchkit.sim_server.client import SimServerBenchmarkAdapter
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "starRoboEval's `benchkit` package is required. Install starVLA/starRoboEval "
            "(https://github.com/starVLA/starRoboEval) into this Python environment."
        ) from exc

    benchmark = SimServerBenchmarkAdapter(args.sim_server, token, timeout=args.sim_server_timeout)
    if benchmark.descriptor.name != args.benchmark:
        raise SystemExit(f"Connected sim server serves {benchmark.descriptor.name!r}, expected {args.benchmark!r}")

    policy = StarRoboEvalVLMPolicy(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        max_new_tokens=args.max_new_tokens,
        max_chunk_length=args.max_chunk_length,
        sample=args.sample,
        seed=args.seed,
        image_max_edge=args.image_max_edge,
    )
    request = RunRequest(
        output_dir=args.output_dir,
        run_id=args.run_id,
        seed=args.seed,
        episode_limit=args.episodes,
        max_steps=args.max_steps,
        max_policy_calls=args.max_policy_calls,
        replan_interval=getattr(benchmark, "required_replan_interval", None),
        invalid_action_handling="feedback",
    )
    EvaluationRunner().run(policy, benchmark, request)


if __name__ == "__main__":
    main()
