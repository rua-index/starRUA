"""Shared prompt protocol, exceptions, and JSON action parsing for StarRUA agents."""

import json

# The prompt and camera labels use the LIBERO training protocol verbatim.
# Copyright contributors to the PEAR project, Apache-2.0. See starRUA/eval/robot/PEAR-LICENSE.
SYSTEM_PROMPT = """You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

```json
<action>
```

## ENVIRONMENT

{agentview}
- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, +x points toward the top of its image and +y toward its right.
- the episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet.

## TASK

"""

STANDARD_AGENTVIEW = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, "
    "+x points toward the bottom of the image and +y toward its left."
)
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."


class InvalidResponse(ValueError):
    """A completed turn cannot be executed. Keep its text for the episode record."""

    stop_reason = "invalid_response"

    def __init__(self, message, response):
        super().__init__(message)
        self.response = response


class GenerationLimit(InvalidResponse):
    """Decoding exhausted its token budget before end-of-turn."""

    def __init__(self, budget, response, *, context_exhausted=False):
        super().__init__(f"Turn reached its {budget}-token limit before end-of-turn", response)
        self.stop_reason = "context_limit" if context_exhausted else "generation_limit"


class PolicyContextLimit(ValueError):
    """The conversation and its camera frames no longer fit the model context."""


def build_system_prompt(instruction: str, *, standard_camera: bool = True) -> str:
    view = STANDARD_AGENTVIEW if standard_camera else "- agentview: a fixed camera."
    return SYSTEM_PROMPT.replace("{agentview}", view) + instruction + "\n"


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def parse_action(response: str, *, validator=None):
    """Read one terminal fenced JSON command, excluding examples inside <think> reasoning."""
    if "<think>" in response and "</think>" not in response:
        raise InvalidResponse("The model did not finish its reasoning", response)
    answer = response.rpartition("</think>")[2]
    blocks = answer.rstrip().split("```")
    if len(blocks) != 3 or blocks[2] or not blocks[1].startswith("json"):
        raise InvalidResponse("Expected one final fenced json action", response)
    try:
        action = json.loads(blocks[1].removeprefix("json"), object_pairs_hook=_unique_keys)
        if validator is not None:
            validator(action)
    except (ValueError, OverflowError) as exc:
        raise InvalidResponse(str(exc), response) from exc
    return action
