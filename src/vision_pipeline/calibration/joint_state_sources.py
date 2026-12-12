"""Where joint angles come from, chosen by a rig file's ``joint_state.transport``.

Every transport reads joint state only; none of them can command a robot.

========== ============================================================================
transport  use
========== ============================================================================
udp        Robots driven from another PC through ROS 1 (franka_ros, ...). Run
           ``scripts/ros1_joint_state_bridge.py`` there; it forwards JointState as UDP
           JSON (format in ``joint_state_udp``). Rig keys: ``udp_port``. Arm keys:
           ``topic`` (documentation and the printed bridge command), ``joints`` (the
           published names in model joint order; default: the robot file's
           ``state_joints``).
ros1       Robots on a ROS 1 master reachable from this PC (franka_ros on a NUC).
           Subscribes directly over TCPROS (``ros1_tcpros``): no bridge, no ROS install,
           never registers or publishes. Rig keys: ``master_uri``. Arm keys: ``topic``,
           ``joints`` (as for udp), ``master_uri`` (when an arm has its own master).
cpf_shm    Robots on CPF's real-time driver on this PC (OpenArm). Reads the driver's
           seqlocked shared-memory status block. Rig keys: ``hw_dir`` (the openarm_hw
           checkout, for ``tools/shm_layout.py``), ``shm_name``. Arm keys: ``shm_index``.
========== ============================================================================

To add a transport (ROS 2, libfranka, ...): write a class with ``poll``, ``read``,
``setup_hint`` and ``close``, two small parsers for its rig and arm keys, and register a
:class:`TransportSpec` in :data:`TRANSPORTS`. Rig files then select it by name.
"""

from __future__ import annotations

import socket
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from vision_pipeline.ros1.tcpros import JointStateSubscriber

from .config_reader import ConfigReader
from .joint_state_udp import DEFAULT_PORT, JointStateError, UdpJointStateReceiver
from .robot_description import RobotDescription

STALE_MS = 500.0


@dataclass(frozen=True, slots=True)
class ArmReading:
    """One arm's latest joint angles in the robot file's joint order."""

    q: NDArray[np.float64]
    dq: NDArray[np.float64]
    age_ms: float
    count: int
    source: str


class JointStateSource(Protocol):
    def poll(self) -> None:
        """Take in whatever arrived since the last call (non-blocking)."""

    def read(self, arm: str) -> tuple[ArmReading | None, str]:
        """The latest reading, or None and a reason an operator can act on."""

    def setup_hint(self) -> str:
        """How to start whatever publishes the joint state."""

    def close(self) -> None: ...


def select_joints(
    arm: str, names: Sequence[str], values: NDArray[np.float64], wanted: Sequence[str]
) -> NDArray[np.float64]:
    """``values`` reordered from ``names`` to ``wanted``; every wanted name must be present."""

    index = {name: k for k, name in enumerate(names)}
    missing = [name for name in wanted if name not in index]
    if missing:
        raise JointStateError(
            f"{arm}: joint state has no {missing}; it publishes {list(names)}. "
            "Set arms.<arm>.state.joints in the rig file."
        )
    return np.asarray(values, dtype=np.float64)[[index[name] for name in wanted]].copy()


class _SpeedEstimator:
    """Joint speed from consecutive messages, for publishers that send no velocity."""

    def __init__(self) -> None:
        self._previous: dict[str, tuple[int, float, NDArray[np.float64]]] = {}
        self._speed: dict[str, NDArray[np.float64]] = {}

    def update(
        self, arm: str, seq: int, received: float, q: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        previous = self._previous.get(arm)
        if previous is None or previous[0] != seq:
            if previous is not None and received - previous[1] > 1e-3:
                self._speed[arm] = (q - previous[2]) / (received - previous[1])
            self._previous[arm] = (seq, received, q)
        return self._speed.get(arm, np.full_like(q, np.inf))


# ---------------------------------------------------------------------------------------
# udp: ROS 1 bridge on the robot PC


class UdpJointStateSource:
    def __init__(self, options: Mapping[str, Any], arms: Mapping[str, Mapping[str, Any]]):
        self._arms = arms
        self.receiver = UdpJointStateReceiver(int(options["udp_port"]))
        self._speed = _SpeedEstimator()

    def poll(self) -> None:
        self.receiver.poll()

    def read(self, arm: str) -> tuple[ArmReading | None, str]:
        sample = self.receiver.latest(arm)
        if sample is None:
            return None, (
                f"{arm}: no joint state on UDP {self.receiver.port}; is the bridge running "
                "with --to this PC?"
            )
        age = sample.age_ms()
        if age > STALE_MS:
            return None, f"{arm}: joint state {age:.0f} ms old; bridge or driver stopped?"
        try:
            q, dq = sample.select(self._arms[arm]["joints"])
        except JointStateError as error:
            return None, str(error)
        if sample.dq.size == 0:
            # No velocities published: estimate them so the stillness gate still works.
            dq = self._speed.update(arm, sample.seq, sample.received_monotonic, q)
        return ArmReading(q, dq, age, sample.count, f"udp from {sample.sender}"), ""

    def setup_hint(self) -> str:
        pairs = " ".join(
            f"{name}={entry.get('topic') or '<sensor_msgs/JointState topic>'}"
            for name, entry in self._arms.items()
        )
        return (
            "on the robot PC (read-only bridge):\n"
            f"  python3 scripts/ros1_joint_state_bridge.py --to {socket.gethostname()}:"
            f"{self.receiver.port} {pairs}\n"
            f"  (this PC: {', '.join(local_addresses()) or 'no address found'})"
        )

    def close(self) -> None:
        self.receiver.close()


def _udp_options(config: ConfigReader) -> dict[str, Any]:
    port = config.integer("udp_port", DEFAULT_PORT)
    if not 0 < port < 65536:
        raise config.error("udp_port", "must be a port number")
    return {"udp_port": port}


def _udp_arm(config: ConfigReader, robot: RobotDescription) -> dict[str, Any]:
    joints = config.texts("joints", robot.state_joints)
    if len(joints) != len(robot.joints):
        raise config.error("joints", f"must list {len(robot.joints)} names ({robot.name})")
    topic = config.text("topic", None)
    return {"joints": joints, "topic": topic}


def local_addresses() -> list[str]:
    addresses: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addresses.add(str(info[4][0]))
    except OSError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))
            addresses.add(str(probe.getsockname()[0]))
        except OSError:
            pass
    return sorted(address for address in addresses if not address.startswith("127."))


# ---------------------------------------------------------------------------------------
# ros1: subscribe directly to a ROS 1 master on the network


class Ros1JointStateSource:
    def __init__(self, options: Mapping[str, Any], arms: Mapping[str, Mapping[str, Any]]):
        self._arms = arms
        self._subscribers = {
            name: JointStateSubscriber(
                str(entry.get("master_uri") or options["master_uri"]), str(entry["topic"])
            )
            for name, entry in arms.items()
        }
        self._speed = _SpeedEstimator()

    def poll(self) -> None:
        return None

    def read(self, arm: str) -> tuple[ArmReading | None, str]:
        subscriber = self._subscribers[arm]
        latest = subscriber.latest()
        if latest is None:
            return (
                None,
                f"{arm}: {subscriber.topic} on {subscriber.master_uri}: {subscriber.status}",
            )
        message, received = latest
        age = (time.monotonic() - received) * 1e3
        if age > STALE_MS:
            return None, f"{arm}: {subscriber.topic} silent for {age:.0f} ms ({subscriber.status})"
        wanted = self._arms[arm]["joints"]
        try:
            q = select_joints(arm, message.names, message.position, wanted)
            if message.velocity.size == message.position.size:
                dq = select_joints(arm, message.names, message.velocity, wanted)
            else:
                dq = self._speed.update(arm, message.seq, received, q)
        except JointStateError as error:
            return None, str(error)
        return ArmReading(q, dq, age, subscriber.count, f"ros1 {subscriber.publisher}"), ""

    def setup_hint(self) -> str:
        lines = [
            f"{name}: {sub.topic} via {sub.master_uri}" for name, sub in self._subscribers.items()
        ]
        return (
            "reading ROS 1 directly (read-only, no bridge); start the robot bringup "
            "(roscore + franka_control) there. " + "; ".join(lines)
        )

    def close(self) -> None:
        for subscriber in self._subscribers.values():
            subscriber.close()


def _master_uri(config: ConfigReader, required: bool) -> str | None:
    uri: str | None = config.text("master_uri") if required else config.text("master_uri", None)
    if uri is not None and not uri.startswith("http://"):
        raise config.error("master_uri", "must look like http://10.42.0.1:11311")
    return uri


def _ros1_options(config: ConfigReader) -> dict[str, Any]:
    return {"master_uri": _master_uri(config, True)}


def _ros1_arm(config: ConfigReader, robot: RobotDescription) -> dict[str, Any]:
    joints = config.texts("joints", robot.state_joints)
    if len(joints) != len(robot.joints):
        raise config.error("joints", f"must list {len(robot.joints)} names ({robot.name})")
    return {
        "topic": config.text("topic"),
        "joints": joints,
        "master_uri": _master_uri(config, False),
    }


# ---------------------------------------------------------------------------------------
# cpf_shm: CPF's real-time driver on this PC


class CpfSharedMemorySource:
    def __init__(
        self,
        options: Mapping[str, Any],
        arms: Mapping[str, Mapping[str, Any]],
        *,
        reader: Any = None,
    ):
        self._arms = arms
        self._options = options
        if reader is None:
            from .openarm_cpf import SharedMemoryArms

            reader = SharedMemoryArms(Path(options["hw_dir"]), str(options["shm_name"]))
        self._shm = reader

    def poll(self) -> None:
        return None

    def read(self, arm: str) -> tuple[ArmReading | None, str]:
        entry = self._arms[arm]
        state = self._shm.read(int(entry["shm_index"]))
        if state is None or not state.publishing:
            return None, self._shm.why_not_publishing(state, arm)
        if state.fault != 0:
            return None, f"{arm}: driver fault {state.fault}"
        if state.q.shape[0] != entry["joint_count"]:
            return None, (
                f"{arm}: shm slot {entry['shm_index']} has {state.q.shape[0]} joints, the robot "
                f"file {entry['joint_count']}"
            )
        source = f"shm {self._options['shm_name']}[{entry['shm_index']}]"
        return ArmReading(state.q, state.dq, state.age_ms, state.cycles, source), ""

    def setup_hint(self) -> str:
        arms = ", ".join(f"{name} slot {e['shm_index']}" for name, e in self._arms.items())
        return (
            f"start the CPF driver for each arm ({arms}) on segment {self._options['shm_name']}, "
            f"from {self._options['hw_dir']}; hand-guide in a compliant mode (damp or gravity)"
        )

    def close(self) -> None:
        self._shm.close()


def _cpf_options(config: ConfigReader) -> dict[str, Any]:
    hw_dir = config.path("hw_dir")
    if not (hw_dir / "tools" / "shm_layout.py").is_file():
        raise config.error("hw_dir", f"{hw_dir} has no tools/shm_layout.py")
    name = config.text("shm_name")
    if not name.startswith("/"):
        raise config.error("shm_name", "must start with '/'")
    return {"hw_dir": str(hw_dir), "shm_name": name}


def _cpf_arm(config: ConfigReader, robot: RobotDescription) -> dict[str, Any]:
    index = config.integer("shm_index")
    if index < 0:
        raise config.error("shm_index", "must be >= 0")
    return {"shm_index": index}


# ---------------------------------------------------------------------------------------
# Registry


@dataclass(frozen=True, slots=True)
class TransportSpec:
    name: str
    summary: str
    parse_options: Callable[[ConfigReader], dict[str, Any]]
    parse_arm: Callable[[ConfigReader, RobotDescription], dict[str, Any]]
    factory: Callable[[Mapping[str, Any], Mapping[str, Mapping[str, Any]]], JointStateSource]


TRANSPORTS: dict[str, TransportSpec] = {
    "udp": TransportSpec(
        "udp",
        "ROS 1 JointState forwarded by scripts/ros1_joint_state_bridge.py",
        _udp_options,
        _udp_arm,
        UdpJointStateSource,
    ),
    "ros1": TransportSpec(
        "ros1",
        "ROS 1 JointState read directly from the master over TCPROS",
        _ros1_options,
        _ros1_arm,
        Ros1JointStateSource,
    ),
    "cpf_shm": TransportSpec(
        "cpf_shm",
        "CPF real-time driver status block in shared memory",
        _cpf_options,
        _cpf_arm,
        CpfSharedMemorySource,
    ),
}


def transport(name: str) -> TransportSpec:
    try:
        return TRANSPORTS[name]
    except KeyError as error:
        raise JointStateError(
            f"unknown joint-state transport {name!r}; have {sorted(TRANSPORTS)}"
        ) from error


__all__ = [
    "STALE_MS",
    "TRANSPORTS",
    "ArmReading",
    "CpfSharedMemorySource",
    "JointStateSource",
    "Ros1JointStateSource",
    "TransportSpec",
    "UdpJointStateSource",
    "local_addresses",
    "transport",
]
