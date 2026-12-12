"""Surface samples of the OpenArm MuJoCo model, posed by joint state, for depth registration.

The visual meshes of the model are sampled once, area-weighted, in each geom's own frame.
For a joint configuration ``mj_kinematics`` places every geom, and the samples are carried
into the world frame (``openarm_body_link0``). Registering a depth cloud against these
samples with :mod:`cloud_registration` gives the camera pose without any marker on the
robot. Fingers are excluded because the gripper joints are not published over shared
memory; the static body and the two arms are separate groups so an arm whose driver is
not running can be left out.
"""

from __future__ import annotations

import fnmatch
import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .hand_eye import Matrix, make_transform
from .openarm_cpf import CpfRigError

GROUPS = ("body", "right", "left")


@dataclass(frozen=True, slots=True)
class SurfaceSamples:
    """World-frame surface points with unit normals and the geom each came from."""

    points: NDArray[np.float64]
    normals: NDArray[np.float64]
    geom_ids: NDArray[np.int32]

    @property
    def count(self) -> int:
        return int(self.points.shape[0])


def _group_of(body_name: str) -> str | None:
    """``body`` is everything that never moves: the torso and both shoulder mounts (link0)."""

    if body_name.startswith("openarm_body") or body_name.endswith("_link0"):
        return "body"
    if body_name.startswith("openarm_right"):
        return "right"
    if body_name.startswith("openarm_left"):
        return "left"
    return None


def sample_mesh_surface(
    model: Any,
    mesh_id: int,
    rng: np.random.Generator,
    density: float,
    minimum: int,
    maximum: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Area-weighted surface samples and face normals of one MuJoCo mesh, in the geom frame."""

    vert_start, vert_count = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    face_start, face_count = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
    vertices = np.asarray(model.mesh_vert[vert_start : vert_start + vert_count], dtype=np.float64)
    faces = np.asarray(model.mesh_face[face_start : face_start + face_count], dtype=np.int64)
    triangles = vertices[faces]
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(edge_a, edge_b)
    double_area = np.linalg.norm(cross, axis=1)
    keep = double_area > 1e-14
    if not np.any(keep):
        return None
    triangles, edge_a, edge_b, cross, double_area = (
        triangles[keep],
        edge_a[keep],
        edge_b[keep],
        cross[keep],
        double_area[keep],
    )
    area = 0.5 * double_area
    total_area = float(area.sum())
    count = int(min(max(round(total_area * density), minimum), maximum))
    chosen = rng.choice(area.shape[0], size=count, p=area / total_area)
    u = rng.random(count)
    v = rng.random(count)
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    points = triangles[chosen, 0] + u[:, None] * edge_a[chosen] + v[:, None] * edge_b[chosen]
    normals = cross[chosen] / double_area[chosen][:, None]
    return points, normals


class RobotSurfaceModel:
    """Area-weighted samples of the model's visual meshes, posed by ``mj_kinematics``."""

    def __init__(
        self,
        model_xml: Path,
        *,
        density_per_m2: float = 150_000.0,
        min_points_per_geom: int = 30,
        max_points_per_geom: int = 15_000,
        seed: int = 0,
    ) -> None:
        mujoco: Any = importlib.import_module("mujoco")
        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_xml))
        self.data = mujoco.MjData(self.model)
        model = self.model
        rng = np.random.default_rng(seed)
        self._local: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        self.groups: dict[str, list[int]] = {group: [] for group in GROUPS}
        self.geom_names: dict[int, str] = {}
        for geom in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if "_visual" not in name or int(model.geom_type[geom]) != int(
                mujoco.mjtGeom.mjGEOM_MESH
            ):
                continue
            if "finger" in name:
                continue
            body_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])
            )
            group = _group_of(str(body_name))
            if group is None:
                continue
            samples = self._sample_mesh(
                int(model.geom_dataid[geom]),
                rng,
                density_per_m2,
                min_points_per_geom,
                max_points_per_geom,
            )
            if samples is None:
                continue
            self._local[geom] = samples
            self.groups[group].append(geom)
            self.geom_names[geom] = name
        if not self.groups["body"]:
            raise CpfRigError(f"{model_xml} has no openarm_body visual meshes")
        self._joint_qpos = {
            str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)): int(
                model.jnt_qposadr[joint]
            )
            for joint in range(model.njnt)
        }

    def _sample_mesh(
        self, mesh_id: int, rng: np.random.Generator, density: float, minimum: int, maximum: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        return sample_mesh_surface(self.model, mesh_id, rng, density, minimum, maximum)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(self._joint_qpos)

    def set_joints(self, joints: Mapping[str, float]) -> None:
        """Pose the model with the given joint angles; unspecified joints are zero."""

        self.data.qpos[:] = 0.0
        for name, value in joints.items():
            try:
                self.data.qpos[self._joint_qpos[name]] = float(value)
            except KeyError as error:
                raise CpfRigError(f"joint {name!r} is not in the model") from error
        self._mujoco.mj_kinematics(self.model, self.data)

    def surface(self, joints: Mapping[str, float], groups: Sequence[str]) -> SurfaceSamples:
        """World-frame samples of the requested groups at this joint configuration."""

        unknown = [group for group in groups if group not in self.groups]
        if unknown:
            raise ValueError(f"unknown groups {unknown}; choose from {GROUPS}")
        self.set_joints(joints)
        points: list[NDArray[np.float64]] = []
        normals: list[NDArray[np.float64]] = []
        ids: list[NDArray[np.int32]] = []
        for group in groups:
            for geom in self.groups[group]:
                local_points, local_normals = self._local[geom]
                rotation = np.asarray(self.data.geom_xmat[geom], dtype=np.float64).reshape(3, 3)
                translation = np.asarray(self.data.geom_xpos[geom], dtype=np.float64)
                points.append(local_points @ rotation.T + translation)
                normals.append(local_normals @ rotation.T)
                ids.append(np.full(local_points.shape[0], geom, dtype=np.int32))
        if not points:
            raise ValueError("no geoms selected")
        return SurfaceSamples(np.concatenate(points), np.concatenate(normals), np.concatenate(ids))

    def body_position(self, joints: Mapping[str, float], body_name: str) -> NDArray[np.float64]:
        self.set_joints(joints)
        mujoco = self._mujoco
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body < 0:
            raise CpfRigError(f"body {body_name!r} is not in the model")
        return np.asarray(self.data.xpos[body], dtype=np.float64).copy()


# ---------------------------------------------------------------------------------------
# Several separately mounted arms, each from its own single-arm model (Franka, KUKA, ...)


@dataclass(frozen=True, slots=True)
class ArmModelSpec:
    """One arm: its own MJCF, where that model's origin sits in the rig frame, its joints.

    ``joint_names`` are the model's joints in the order joint states are given. Bodies with
    no joint between them and the model origin (the mounting link) never move; every
    other body with a visual mesh moves with the joints. Visual meshes are the mesh geoms
    in ``geom_group`` (MuJoCo Menagerie puts visuals in group 2 and collision meshes in
    group 3); bodies matching
    ``exclude_bodies`` (glob patterns) are left out, for example a gripper that is not
    mounted on the real arm.
    """

    name: str
    model_xml: Path
    reference_from_base: Matrix
    joint_names: tuple[str, ...]
    flange_body: str = "link7"
    geom_group: int = 2
    exclude_bodies: tuple[str, ...] = ()


class _ArmInstance:
    def __init__(self, spec: ArmModelSpec, mujoco: Any, model: Any) -> None:
        self.spec = spec
        self._mujoco = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        self.reference_from_base = np.asarray(spec.reference_from_base, dtype=np.float64)
        joint_ids = []
        for name in spec.joint_names:
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint < 0:
                raise CpfRigError(f"{spec.name}: joint {name!r} is not in {spec.model_xml}")
            joint_ids.append(int(joint))
        self.qpos_index = np.asarray([int(model.jnt_qposadr[j]) for j in joint_ids])
        flange = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.flange_body)
        if flange < 0:
            raise CpfRigError(f"{spec.name}: body {spec.flange_body!r} is not in {spec.model_xml}")
        self.flange_id = int(flange)
        chain: list[int] = []
        cursor = self.flange_id
        while cursor != 0:
            start = int(model.body_jntadr[cursor])
            chain.extend(range(start, start + int(model.body_jntnum[cursor])))
            cursor = int(model.body_parentid[cursor])
        if set(chain) != set(joint_ids):
            raise CpfRigError(
                f"{spec.name}: the joints between the model origin and {spec.flange_body!r} "
                f"are not exactly {list(spec.joint_names)}"
            )

    def pose(self, q: NDArray[np.float64] | None) -> None:
        self.data.qpos[:] = 0.0
        if q is not None:
            q = np.asarray(q, dtype=np.float64).reshape(-1)
            if q.shape[0] != self.qpos_index.shape[0]:
                raise ValueError(
                    f"{self.spec.name}: expected {self.qpos_index.shape[0]} joint angles, "
                    f"got {q.shape[0]}"
                )
            self.data.qpos[self.qpos_index] = q
        self._mujoco.mj_kinematics(self.model, self.data)


class MultiArmSurfaceModel:
    """Visual-mesh samples of several arms, each placed at its base pose in the rig frame.

    Groups are ``<arm>_base`` (the fixed mounting link, needs no joint state) and
    ``<arm>`` (every moving link, needs that arm's joint angles). Identical model files
    are loaded and sampled once.
    """

    def __init__(
        self,
        arms: Sequence[ArmModelSpec],
        *,
        density_per_m2: float = 150_000.0,
        min_points_per_geom: int = 30,
        max_points_per_geom: int = 15_000,
        seed: int = 0,
    ) -> None:
        if not arms:
            raise ValueError("at least one arm is required")
        names = [arm.name for arm in arms]
        if len(set(names)) != len(names):
            raise ValueError(f"arm names must be unique, got {names}")
        mujoco: Any = importlib.import_module("mujoco")
        self._mujoco = mujoco
        models: dict[Path, Any] = {}
        samples: dict[tuple[Path, int], tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        self._arms: dict[str, _ArmInstance] = {}
        # group -> list of (arm, geom id)
        self.groups: dict[str, list[tuple[str, int]]] = {}
        self._local: dict[tuple[str, int], tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        for spec in arms:
            path = Path(spec.model_xml).expanduser().resolve()
            if path not in models:
                models[path] = mujoco.MjModel.from_xml_path(str(path))
            model = models[path]
            arm = _ArmInstance(spec, mujoco, model)
            self._arms[spec.name] = arm
            base_group, moving_group = f"{spec.name}_base", spec.name
            self.groups[base_group] = []
            self.groups[moving_group] = []
            rng = np.random.default_rng(seed)
            for geom in range(model.ngeom):
                if int(model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                    continue
                if int(model.geom_group[geom]) != spec.geom_group:
                    continue
                body = int(model.geom_bodyid[geom])
                if body == 0:
                    continue
                body_name = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body))
                if any(fnmatch.fnmatchcase(body_name, pattern) for pattern in spec.exclude_bodies):
                    continue
                key = (path, geom)
                if key not in samples:
                    sampled = sample_mesh_surface(
                        model,
                        int(model.geom_dataid[geom]),
                        rng,
                        density_per_m2,
                        min_points_per_geom,
                        max_points_per_geom,
                    )
                    if sampled is None:
                        continue
                    samples[key] = sampled
                self._local[(spec.name, geom)] = samples[key]
                group = base_group if self._is_base(arm, body) else moving_group
                self.groups[group].append((spec.name, geom))
            if not self.groups[moving_group]:
                raise CpfRigError(
                    f"{spec.name}: {spec.model_xml} has no mesh geoms in group {spec.geom_group}"
                )

    @staticmethod
    def _is_base(arm: _ArmInstance, body: int) -> bool:
        """True when no joint lies between ``body`` and the model origin."""

        model = arm.model
        cursor = body
        while cursor != 0:
            if int(model.body_jntnum[cursor]) > 0:
                return False
            cursor = int(model.body_parentid[cursor])
        return True

    @property
    def arm_names(self) -> tuple[str, ...]:
        return tuple(self._arms)

    def arm_spec(self, arm: str) -> ArmModelSpec:
        return self._arms[arm].spec

    def surface(
        self, joints: Mapping[str, NDArray[np.float64]], groups: Sequence[str]
    ) -> SurfaceSamples:
        """Rig-frame samples of the requested groups; ``joints`` maps arm name to angles."""

        unknown = [group for group in groups if group not in self.groups]
        if unknown:
            raise ValueError(f"unknown groups {unknown}; choose from {sorted(self.groups)}")
        points: list[NDArray[np.float64]] = []
        normals: list[NDArray[np.float64]] = []
        ids: list[NDArray[np.int32]] = []
        posed: set[str] = set()
        for group in groups:
            members = self.groups[group]
            if not members:
                continue
            arm_name = members[0][0]
            arm = self._arms[arm_name]
            moving = group == arm_name
            if moving and arm_name not in joints:
                raise ValueError(f"group {group!r} needs joint angles for arm {arm_name!r}")
            if arm_name not in posed or moving:
                arm.pose(joints.get(arm_name))
                posed.add(arm_name)
            reference = arm.reference_from_base
            for _, geom in members:
                local_points, local_normals = self._local[(arm_name, geom)]
                rotation = np.asarray(arm.data.geom_xmat[geom], dtype=np.float64).reshape(3, 3)
                translation = np.asarray(arm.data.geom_xpos[geom], dtype=np.float64)
                world_rotation = reference[:3, :3] @ rotation
                world_translation = reference[:3, :3] @ translation + reference[:3, 3]
                points.append(local_points @ world_rotation.T + world_translation)
                normals.append(local_normals @ world_rotation.T)
                ids.append(np.full(local_points.shape[0], geom, dtype=np.int32))
        if not points:
            raise ValueError("no geoms selected")
        return SurfaceSamples(np.concatenate(points), np.concatenate(normals), np.concatenate(ids))

    def flange_pose(self, arm: str, q: NDArray[np.float64]) -> Matrix:
        """Rig-frame pose of the arm's flange body at joint angles ``q``."""

        instance = self._arms[arm]
        instance.pose(q)
        rotation = np.asarray(instance.data.xmat[instance.flange_id], dtype=np.float64)
        pose = make_transform(
            rotation.reshape(3, 3), np.asarray(instance.data.xpos[instance.flange_id])
        )
        return np.asarray(instance.reference_from_base @ pose, dtype=np.float64)


__all__ = [
    "GROUPS",
    "ArmModelSpec",
    "MultiArmSurfaceModel",
    "RobotSurfaceModel",
    "SurfaceSamples",
    "sample_mesh_surface",
]
