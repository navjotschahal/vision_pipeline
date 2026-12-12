"""Rig files for depth-to-model camera calibration: which robots, where, and how they report.

A rig file (``configs/calibration/registration/<rig>.yaml``) describes one physical setup:

- the camera (frame name, serial, stream settings);
- the reference (world) frame the result is expressed in, and where results are stored;
- the marker plate used to localise the camera before ICP (``plate``);
- how joint state arrives (``joint_state.transport``, see ``joint_state_sources``);
- every arm: which robot it is (a file in ``configs/robots/``), where its base sits in
  the reference frame, and its transport-specific ``state`` keys.

Robot-specific facts (model file, joints, flange) live in the robot files, so the same
robot can stand in several rigs. The schema is documented in
``configs/calibration/registration/README.md``; :func:`load_registration_rig` enforces it
and rejects unknown keys.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config_reader import REPOSITORY_ROOT, ConfigReader, open_config, resolve_config
from .hand_eye import Matrix, invert_transform
from .joint_state_sources import TRANSPORTS, JointStateSource
from .model_cloud import MultiArmSurfaceModel
from .robot_description import RobotDescription, load_robot_description
from .robot_profile import urdf_origin_matrix

RIGS_DIR = REPOSITORY_ROOT / "configs" / "calibration" / "registration"


@dataclass(frozen=True, slots=True)
class RigArm:
    name: str
    robot: RobotDescription
    reference_from_base: Matrix
    base_frame: str
    state: Mapping[str, Any]

    @property
    def model_joints(self) -> tuple[str, ...]:
        return self.robot.joints

    @property
    def model_xml(self) -> Path:
        return self.robot.model_xml

    @property
    def flange_body(self) -> str:
        return self.robot.flange_body

    def model_spec(self) -> Any:
        return self.robot.arm_spec(self.name, self.reference_from_base)


@dataclass(frozen=True, slots=True)
class JointStateConfig:
    transport: str
    options: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RegistrationRig:
    name: str
    description: str
    path: Path
    reference_frame: str
    camera_frame: str
    camera_serial: str
    camera_config: Path
    calibration_dir: Path
    plate: dict[str, Any]
    plate_height_m: float | None
    joint_state: JointStateConfig
    arms: dict[str, RigArm]

    def arm(self, name: str) -> RigArm:
        try:
            return self.arms[name]
        except KeyError as error:
            raise ValueError(f"{self.path}: no arm {name!r}; have {sorted(self.arms)}") from error

    def surface_model(self, arms: list[str] | None = None, **sampling: Any) -> MultiArmSurfaceModel:
        chosen = list(self.arms) if arms is None else arms
        return MultiArmSurfaceModel([self.arm(name).model_spec() for name in chosen], **sampling)

    def open_joint_state(self, arms: list[str] | None = None) -> JointStateSource:
        chosen = list(self.arms) if arms is None else arms
        spec = TRANSPORTS[self.joint_state.transport]
        return spec.factory(
            self.joint_state.options, {name: self.arm(name).state for name in chosen}
        )

    @property
    def current_calibration(self) -> Path:
        return self.calibration_dir / "current.json"

    @property
    def sessions_dir(self) -> Path:
        return self.calibration_dir / "registration_sessions"


def _base_pose(config: ConfigReader) -> Matrix:
    xyz = config.numbers("xyz", 3)
    if config.has("rpy") and config.has("yaw_deg"):
        raise config.error("", "give rpy or yaw_deg, not both")
    if config.has("rpy"):
        rpy = config.numbers("rpy", 3)
        config.raw("yaw_deg", None)
    else:
        config.raw("rpy", None)
        rpy = (0.0, 0.0, math.radians(config.number("yaw_deg", 0.0)))
    config.finish()
    return urdf_origin_matrix(xyz, rpy)


_PLATE_PATTERN_KEYS = (
    "pattern",
    "markers_x",
    "markers_y",
    "marker_length_metres",
    "separation_metres",
    "dictionary",
    "ids",
)


def _plate(config: ConfigReader) -> tuple[dict[str, Any], float | None]:
    record: dict[str, Any] = {"pattern": config.text("pattern")}
    if record["pattern"] != "aruco_grid":
        raise config.error("pattern", "only aruco_grid (ArUco or AprilTag grid) is supported")
    record["markers_x"] = config.integer("markers_x")
    record["markers_y"] = config.integer("markers_y")
    record["marker_length_metres"] = config.number("marker_length_metres")
    record["separation_metres"] = config.number("separation_metres")
    record["dictionary"] = config.text("dictionary")
    ids = config.raw("ids", None)
    if ids is not None:
        if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
            raise config.error("ids", "must be a list of integers")
        record["ids"] = ids
    height = config.number("height_mm", None)
    config.finish()
    return record, None if height is None else height / 1000.0


def load_registration_rig(name_or_path: str | Path) -> RegistrationRig:
    """Load ``configs/calibration/registration/<name>.yaml`` (or a path), fully validated."""

    path = resolve_config(name_or_path, RIGS_DIR, "rig")
    config = open_config(path)
    name = config.text("rig")
    description = config.text("description")
    reference_frame = config.text("reference_frame")
    calibration_dir = config.path("calibration_dir", must_exist=False)
    camera = config.section("camera")
    assert camera is not None
    camera_frame = camera.text("frame")
    camera_serial = str(camera.raw("serial"))
    camera_config = camera.path("stream_config")
    camera.finish()
    plate_section = config.section("plate")
    assert plate_section is not None
    plate, plate_height = _plate(plate_section)
    state = config.section("joint_state")
    assert state is not None
    transport_name = state.text("transport")
    if transport_name not in TRANSPORTS:
        raise state.error("transport", f"must be one of {sorted(TRANSPORTS)}")
    spec = TRANSPORTS[transport_name]
    options = spec.parse_options(state)
    state.finish()
    arms_section = config.section("arms")
    assert arms_section is not None
    arms: dict[str, RigArm] = {}
    for arm_name in arms_section.key_names():
        entry = arms_section.section(arm_name)
        assert entry is not None
        robot = load_robot_description(entry.text("robot"))
        base = entry.section("base_in_reference")
        assert base is not None
        reference_from_base = _base_pose(base)
        base_frame = entry.text("base_frame")
        arm_state = entry.section("state")
        assert arm_state is not None
        parsed = spec.parse_arm(arm_state, robot)
        parsed["joint_count"] = len(robot.joints)
        arm_state.finish()
        entry.finish()
        arms[arm_name] = RigArm(arm_name, robot, reference_from_base, base_frame, parsed)
    arms_section.finish()
    if not arms:
        raise config.error("arms", "needs at least one arm")
    config.finish()
    if path.stem != name:
        raise config.error("rig", f"is {name!r} but the file is named {path.name}")
    return RegistrationRig(
        name=name,
        description=description,
        path=path,
        reference_frame=reference_frame,
        camera_frame=camera_frame,
        camera_serial=camera_serial,
        camera_config=camera_config,
        calibration_dir=calibration_dir,
        plate=plate,
        plate_height_m=plate_height,
        joint_state=JointStateConfig(transport_name, options),
        arms=arms,
    )


def known_rigs() -> list[str]:
    return sorted(path.stem for path in RIGS_DIR.glob("*.yaml"))


def base_from_camera(rig: RegistrationRig, arm: str, world_from_camera: Matrix) -> Matrix:
    """The camera in one arm's own base frame (independent of the measured layout)."""

    return np.asarray(invert_transform(rig.arm(arm).reference_from_base) @ world_from_camera)


def matrix_to_xyz_quat(matrix: Matrix) -> tuple[list[float], list[float]]:
    """Translation and an x, y, z, w quaternion (ROS order)."""

    rotation = matrix[:3, :3]
    w = math.sqrt(max(0.0, 1.0 + rotation[0, 0] + rotation[1, 1] + rotation[2, 2])) / 2.0
    x = math.sqrt(max(0.0, 1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])) / 2.0
    y = math.sqrt(max(0.0, 1.0 - rotation[0, 0] + rotation[1, 1] - rotation[2, 2])) / 2.0
    z = math.sqrt(max(0.0, 1.0 - rotation[0, 0] - rotation[1, 1] + rotation[2, 2])) / 2.0
    x = math.copysign(x, rotation[2, 1] - rotation[1, 2])
    y = math.copysign(y, rotation[0, 2] - rotation[2, 0])
    z = math.copysign(z, rotation[1, 0] - rotation[0, 1])
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    return [float(v) for v in matrix[:3, 3]], [x / norm, y / norm, z / norm, w / norm]


__all__ = [
    "RIGS_DIR",
    "JointStateConfig",
    "RegistrationRig",
    "RigArm",
    "base_from_camera",
    "known_rigs",
    "load_registration_rig",
    "matrix_to_xyz_quat",
]
