"""OpenAI-compatible VLM service client (vLLM / SGLang / remote APIs) for StarRUA."""

import base64
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
import io
import json
import os
import urllib.error
import urllib.request

from .protocol import (
    REMINDER,
    GenerationLimit,
    InvalidResponse,
    PolicyContextLimit,
    build_system_prompt,
    parse_action,
)


def _encode_image_data_url(frame, image_format: str = "jpeg", jpeg_quality: int = 92) -> str:
    from PIL import Image

    image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
    rgb = image.convert("RGB")
    buf = io.BytesIO()
    fmt = image_format.lower()
    if fmt in {"jpg", "jpeg"}:
        rgb.save(buf, format="JPEG", quality=jpeg_quality)
        mime = "image/jpeg"
    elif fmt == "png":
        rgb.save(buf, format="PNG")
        mime = "image/png"
    else:
        raise ValueError(f"Unsupported image_format {image_format!r}. Choose 'jpeg' or 'png'.")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _extract_response_text(choice: dict) -> str:
    message = choice.get("message") or {}
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if reasoning and "<think>" not in content:
        return f"<think>\n{reasoning}\n</think>\n{content}"
    return content


def _models_endpoint(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    return f"{url}/models"


def list_service_models(base_url: str, *, api_key: str | None = None, timeout: float = 15.0) -> list[str]:
    """Query `/v1/models` on an OpenAI-compatible VLM server and return advertised model IDs."""
    key = api_key or os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    request = urllib.request.Request(
        _models_endpoint(base_url),
        headers={"Authorization": f"Bearer {key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to query VLM service models at {base_url}: {exc}") from exc
    return [entry["id"] for entry in payload.get("data", []) if isinstance(entry, dict) and "id" in entry]


class OpenAIVLMPolicy:
    """Multi-turn robot policy backed by an OpenAI-compatible `/v1/chat/completions` VLM service."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        max_new_tokens: int = 8192,
        sample: bool = False,
        temperature: float | None = None,
        top_p: float = 0.95,
        seed: int | None = 7,
        stop: tuple[str, ...] = ("<|im_end|>",),
        timeout: float = 180.0,
        image_format: str = "jpeg",
        validator=None,
        camera_descriptions: Mapping[str, str] | None = None,
        camera_names: Sequence[str] | None = None,
        extra_env_notes: Sequence[str] = (),
    ):
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.endpoint = base_url.rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint = f"{self.endpoint}/chat/completions"
        self.model = model
        self.api_key = api_key or os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        self.max_new_tokens = int(max_new_tokens)
        self.sample = bool(sample)
        self.temperature = temperature if temperature is not None else (1.0 if sample else 0.0)
        self.top_p = top_p
        self.seed = seed
        self.stop = list(stop) if stop else None
        self.timeout = float(timeout)
        self.image_format = image_format
        self.validator = validator
        self.default_camera_descriptions = dict(camera_descriptions) if camera_descriptions is not None else None
        if camera_names is not None:
            self.camera_names = tuple(camera_names)
        elif camera_descriptions is not None:
            self.camera_names = tuple(camera_descriptions.keys())
        else:
            self.camera_names = ("agentview", "wrist")
        self.default_extra_env_notes = tuple(extra_env_notes)
        self.messages: list[dict] = []

    def reset(
        self,
        instruction: str,
        *,
        standard_camera: bool = True,
        camera_descriptions: Mapping[str, str] | None = None,
        extra_env_notes: Sequence[str] | None = None,
    ) -> None:
        descriptions = self.default_camera_descriptions if camera_descriptions is None else camera_descriptions
        notes = self.default_extra_env_notes if extra_env_notes is None else extra_env_notes
        if descriptions is not None:
            self.camera_names = tuple(descriptions.keys())
        prompt = build_system_prompt(
            instruction,
            standard_camera=standard_camera,
            camera_descriptions=descriptions,
            extra_env_notes=notes,
        )
        self.messages = [{"role": "system", "content": prompt}]

    def _post_completion(self, payload: dict) -> dict:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        request = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 400 and any(
                hint in body.lower() for hint in ("maximum context length", "context_length", "too many tokens")
            ):
                raise PolicyContextLimit(body) from exc
            raise RuntimeError(f"VLM service HTTP {exc.code} from {self.endpoint}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to reach VLM service at {self.endpoint}: {exc.reason}") from exc

    def _normalize_named_frames(self, frames, camera_names: Sequence[str] | None) -> list[tuple[str, object]]:
        if len(frames) == 1 and isinstance(frames[0], Mapping):
            return list(frames[0].items())
        names = tuple(camera_names) if camera_names is not None else self.camera_names
        if len(frames) != len(names):
            raise ValueError(f"Expected {len(names)} frames ({names}), got {len(frames)}")
        return list(zip(names, frames))

    def act(self, state, *frames, camera_names: Sequence[str] | None = None):
        """Send current state + camera frames to the VLM service and parse the next action."""
        if not self.messages:
            raise RuntimeError("Call reset(instruction) before starting a trial")

        named_frames = self._normalize_named_frames(frames, camera_names)
        blocks = [{"type": "text", "text": json.dumps(state, allow_nan=False) + "\n\n" + REMINDER}]
        for name, frame in named_frames:
            url = _encode_image_data_url(frame, image_format=self.image_format)
            blocks.append({"type": "text", "text": f"[{name}]"})
            blocks.append({"type": "image_url", "image_url": {"url": url}})
        self.messages.append({"role": "user", "content": blocks})

        payload = {
            "model": self.model,
            "messages": self.messages,
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
        }
        if self.sample:
            payload["top_p"] = self.top_p
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.stop:
            payload["stop"] = self.stop

        body = self._post_completion(payload)
        choices = body.get("choices") or []
        if not choices:
            raise InvalidResponse("VLM service returned no choices", json.dumps(body))
        choice = choices[0]
        response = _extract_response_text(choice)
        if choice.get("finish_reason") == "length":
            raise GenerationLimit(self.max_new_tokens, response, context_exhausted=False)
        action = parse_action(response, validator=self.validator)
        self.messages.append({"role": "assistant", "content": response})
        return response, action


@contextmanager
def open_vlm_service_policy(
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    max_new_tokens: int = 8192,
    sample: bool = False,
    seed: int | None = 7,
    timeout: float = 180.0,
    image_format: str = "jpeg",
    validator=None,
    camera_descriptions: Mapping[str, str] | None = None,
    camera_names: Sequence[str] | None = None,
    extra_env_notes: Sequence[str] = (),
):
    """Expose an `OpenAIVLMPolicy` with the same `predict(state, views, instruction)` interface as `open_policy`."""
    policy = OpenAIVLMPolicy(
        base_url=base_url,
        model=model,
        api_key=api_key,
        max_new_tokens=max_new_tokens,
        sample=sample,
        seed=seed,
        timeout=timeout,
        image_format=image_format,
        validator=validator,
        camera_descriptions=camera_descriptions,
        camera_names=camera_names,
        extra_env_notes=extra_env_notes,
    )

    def predict(
        state,
        views,
        instruction,
        *,
        standard_camera=True,
        camera_descriptions=None,
        extra_env_notes=None,
    ):
        if instruction is not None:
            policy.reset(
                instruction,
                standard_camera=standard_camera,
                camera_descriptions=camera_descriptions,
                extra_env_notes=extra_env_notes,
            )
        try:
            if isinstance(views, Mapping):
                response, action = policy.act(state, views)
            else:
                response, action = policy.act(state, *views)
            return {"response": response, "action": action}
        except InvalidResponse as error:
            return {"stop_reason": error.stop_reason, "error": str(error), "response": error.response}
        except PolicyContextLimit as error:
            return {"stop_reason": "context_limit", "error": str(error)}

    yield predict
