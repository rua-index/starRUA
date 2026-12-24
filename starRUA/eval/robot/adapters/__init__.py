"""Benchmark adapters bridging robot simulators to StarRUA's OpenAI VLM agent protocol."""

from .calvin import CalvinAdapter
from .metaworld import MetaWorldAdapter
from .robocasa365 import RoboCasa365Adapter
from .simpler_env import SimplerEnvAdapter
from .vla_arena import VLAArenaAdapter

ADAPTER_CLASSES = {
    "vla_arena": VLAArenaAdapter,
    "metaworld": MetaWorldAdapter,
    "simpler_env": SimplerEnvAdapter,
    "calvin": CalvinAdapter,
    "robocasa365": RoboCasa365Adapter,
}


def get_adapter(name: str, **kwargs):
    if name not in ADAPTER_CLASSES:
        raise ValueError(f"Unknown benchmark adapter {name!r}. Choose from {sorted(ADAPTER_CLASSES)}.")
    return ADAPTER_CLASSES[name](**kwargs)


__all__ = [
    "ADAPTER_CLASSES",
    "CalvinAdapter",
    "MetaWorldAdapter",
    "RoboCasa365Adapter",
    "SimplerEnvAdapter",
    "VLAArenaAdapter",
    "get_adapter",
]
