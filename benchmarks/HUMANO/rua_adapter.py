"""HUMANO whole-body humanoid suite adapter for StarRUA VLM agents."""

from benchmarks.SIMPLE.rua_adapter import SIMPLE_SCHEMA, SimpleHumanoidAdapter

HUMANO_SCHEMA = SIMPLE_SCHEMA


class HumanoAdapter(SimpleHumanoidAdapter):
    """HUMANO 8-suite ID/OOD whole-body humanoid adapter (`ego` camera, dual-arm + base + torso)."""

    name = "humano"
    action_schema = HUMANO_SCHEMA
    default_max_steps = 600
    default_max_turns = 60

    def camera_descriptions(self, *, standard_camera: bool = True) -> dict[str, str]:
        return {"ego": "egocentric humanoid head RGB camera observing the manipulation scene."}
