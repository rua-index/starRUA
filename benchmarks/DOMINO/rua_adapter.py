"""DOMINO dynamic bimanual manipulation adapter for StarRUA VLM agents."""

from benchmarks.Robotwin.rua_adapter import ROBOTWIN_SCHEMA, RoboTwinAdapter

DOMINO_SCHEMA = ROBOTWIN_SCHEMA


class DominoAdapter(RoboTwinAdapter):
    """Bimanual 14-DoF adapter tuned for dynamic-object manipulation tasks in DOMINO."""

    name = "domino"
    action_schema = DOMINO_SCHEMA
    default_max_steps = 400
    default_max_turns = 60

    def __init__(self, *, max_joint_step_rad: float = 0.10, max_substeps: int = 8):
        super().__init__(max_joint_step_rad=max_joint_step_rad, max_substeps=max_substeps)

    def extra_env_notes(self) -> tuple[str, ...]:
        return (
            "objects in DOMINO may move dynamically between turns; use shorter responsive moves when tracking targets.",
            "arm joint positions j1..j6 are in radians; gripper width is in [0.0, 1.0] (0 closed, 1 open).",
        )
