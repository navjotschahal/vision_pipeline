"""Robot description files: what one arm is, independent of where it stands.

A file in ``configs/robots/`` names the MuJoCo model that draws the arm, the joints that
move it (base to flange), its flange body, which visual meshes to sample, and the joint
names a controller usually publishes for it. Rig files place robots in a scene and say
how their joint state arrives (``registration_rig``). The schema is documented in
``configs/robots/README.md``; :func:`load_robot_description` enforces it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config_reader import REPOSITORY_ROOT, open_config, resolve_config
from .hand_eye import Matrix
from .model_cloud import ArmModelSpec

ROBOTS_DIR = REPOSITORY_ROOT / "configs" / "robots"


@dataclass(frozen=True, slots=True)
class RobotDescription:
    name: str
    description: str
    path: Path
    model_xml: Path
    joints: tuple[str, ...]
    flange_body: str
    visual_geom_group: int
    exclude_bodies: tuple[str, ...]
    state_joints: tuple[str, ...]

    def arm_spec(self, arm: str, reference_from_base: Matrix) -> ArmModelSpec:
        return ArmModelSpec(
            name=arm,
            model_xml=self.model_xml,
            reference_from_base=reference_from_base,
            joint_names=self.joints,
            flange_body=self.flange_body,
            geom_group=self.visual_geom_group,
            exclude_bodies=self.exclude_bodies,
        )


def load_robot_description(name_or_path: str | Path) -> RobotDescription:
    """Load ``configs/robots/<name>.yaml`` (or a path) and check it against the schema."""

    path = resolve_config(name_or_path, ROBOTS_DIR, "robot")
    config = open_config(path)
    name = config.text("robot")
    description = config.text("description")
    model = config.section("model")
    assert model is not None
    model_xml = model.path("xml")
    joints = model.texts("joints")
    flange_body = model.text("flange_body")
    group = model.integer("visual_geom_group", 2)
    exclude = model.texts("exclude_bodies", ())
    model.finish()
    state_joints = config.texts("state_joints", joints)
    if len(state_joints) != len(joints):
        raise config.error("state_joints", f"must list {len(joints)} names, like model.joints")
    if len(set(joints)) != len(joints):
        raise model.error("joints", "has duplicates")
    config.finish()
    if path.stem != name:
        raise config.error("robot", f"is {name!r} but the file is named {path.name}")
    return RobotDescription(
        name=name,
        description=description,
        path=path,
        model_xml=model_xml,
        joints=joints,
        flange_body=flange_body,
        visual_geom_group=group,
        exclude_bodies=exclude,
        state_joints=state_joints,
    )


def known_robots() -> list[str]:
    return sorted(path.stem for path in ROBOTS_DIR.glob("*.yaml"))


__all__ = ["ROBOTS_DIR", "RobotDescription", "known_robots", "load_robot_description"]
