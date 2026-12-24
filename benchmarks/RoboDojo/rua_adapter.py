"""RoboDojo bimanual ARX X5 14-DoF adapter for StarRUA VLM agents."""

from benchmarks.Robotwin.rua_adapter import ROBOTWIN_SCHEMA, RoboTwinAdapter

ROBODOJO_SCHEMA = ROBOTWIN_SCHEMA


class RoboDojoAdapter(RoboTwinAdapter):
    """ARX X5 14-DoF absolute joint-position bimanual adapter (`head`, `left_wrist`, `right_wrist`)."""

    name = "robodojo"
    action_schema = ROBODOJO_SCHEMA
    default_max_steps = 600
    default_max_turns = 60

    def __init__(self, *, max_joint_step_rad: float = 0.08, max_substeps: int = 16):
        super().__init__(max_joint_step_rad=max_joint_step_rad, max_substeps=max_substeps)

    def extra_env_notes(self) -> tuple[str, ...]:
        return (
            "robot: bimanual ARX X5 arms; joint angles j1..j6 are in radians and continuous grippers are in [0.0, 1.0].",
        )
