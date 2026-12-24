"""StarRUA VLM agent protocol and OpenAI-compatible inference service client."""

from .client import OpenAIVLMPolicy, list_service_models, open_vlm_service_policy
from .protocol import (
    REMINDER,
    STANDARD_AGENTVIEW,
    SYSTEM_PROMPT,
    GenerationLimit,
    InvalidResponse,
    PolicyContextLimit,
    build_system_prompt,
    parse_action,
    validate_action_schema,
)

__all__ = [
    "GenerationLimit",
    "InvalidResponse",
    "OpenAIVLMPolicy",
    "PolicyContextLimit",
    "REMINDER",
    "STANDARD_AGENTVIEW",
    "SYSTEM_PROMPT",
    "build_system_prompt",
    "list_service_models",
    "open_vlm_service_policy",
    "parse_action",
    "validate_action_schema",
]
