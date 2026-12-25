"""The README quick start must agree with the evaluator and the pinned environment."""

import json
import re
from pathlib import Path

from benchmarks.LIBERO.starrua_libero_control import validate_action
from starRUA.agent.protocol import parse_action

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_rollout_is_accepted_by_the_libero_evaluator():
    record = json.loads(re.search(r'^```json\n(\{\n  "uid".*?)^```$', README, re.S | re.M)[1])
    replies = [message["content"] for message in record["messages"] if message["role"] == "assistant"]
    assert len(replies) == 2
    for reply in replies:
        assert parse_action(reply, validator=validate_action).keys() == {"arm", "gripper"}


def test_requirements_pin_the_tested_versions():
    pins = dict(re.findall(r"^([\w-]+)==([\d.]+)", (ROOT / "requirements.txt").read_text(encoding="utf-8"), re.M))
    tested = re.search(r"PyTorch ([\d.]+\d), Transformers ([\d.]+\d) and Accelerate ([\d.]+\d)", README).groups()
    assert (pins["torch"], pins["transformers"], pins["accelerate"]) == tested
