"""Joint state over UDP from a robot PC to the calibration process; read-only, no commands.

Robots driven through ROS 1 (franka_ros, the KUKA FRI stack) publish
``sensor_msgs/JointState`` on their own PC. This PC runs Ubuntu 22.04 without a ROS 1
install and the pipeline needs Python >= 3.11, so instead of linking ROS here a tiny
bridge on the robot PC (``scripts/ros1_joint_state_bridge.py``) forwards the latest
joint state as one JSON datagram per message:

    {"v": 1, "arm": "right", "seq": 17, "stamp": 1764980000.123,
     "names": ["panda_joint1", ...], "q": [...], "dq": [...]}

``stamp`` is the ROS header time on the robot PC; it is recorded but never compared with
this PC's clock. Freshness is judged by when the datagram arrived here, and the capture
only takes views while the arm is still, so clock offset between the PCs does not matter.
"""

from __future__ import annotations

import json
import math
import socket
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

MESSAGE_VERSION = 1
DEFAULT_PORT = 50555
_MAX_DATAGRAM = 65_507


class JointStateError(ValueError):
    """A datagram or a joint-name mapping does not match what the rig expects."""


@dataclass(frozen=True, slots=True)
class JointSample:
    """The latest joint state of one arm as it arrived here."""

    arm: str
    names: tuple[str, ...]
    q: NDArray[np.float64]
    dq: NDArray[np.float64]
    stamp: float
    seq: int
    received_monotonic: float
    sender: str
    count: int

    def age_ms(self, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        return (now - self.received_monotonic) * 1e3

    def select(self, wanted: Sequence[str]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``q`` and ``dq`` reordered to ``wanted``; every wanted name must be present."""

        index = {name: k for k, name in enumerate(self.names)}
        missing = [name for name in wanted if name not in index]
        if missing:
            raise JointStateError(
                f"{self.arm}: joint state has no {missing}; it publishes {list(self.names)}. "
                "Set state_joints for this arm in the rig file."
            )
        order = np.asarray([index[name] for name in wanted], dtype=np.int64)
        dq = self.dq[order] if self.dq.size == self.q.size else np.zeros(order.size)
        return self.q[order].copy(), np.asarray(dq, dtype=np.float64).copy()


def encode_joint_state(
    arm: str,
    names: Sequence[str],
    q: Sequence[float],
    dq: Sequence[float] = (),
    *,
    stamp: float = 0.0,
    seq: int = 0,
) -> bytes:
    """One datagram; the ROS 1 bridge writes the same JSON without importing this module."""

    message = {
        "v": MESSAGE_VERSION,
        "arm": str(arm),
        "seq": int(seq),
        "stamp": float(stamp),
        "names": [str(name) for name in names],
        "q": [float(value) for value in q],
        "dq": [float(value) for value in dq],
    }
    return json.dumps(message, separators=(",", ":")).encode()


def decode_joint_state(data: bytes) -> dict[str, Any]:
    try:
        message = json.loads(data.decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise JointStateError(f"not a joint-state datagram: {error}") from error
    if not isinstance(message, dict) or message.get("v") != MESSAGE_VERSION:
        raise JointStateError(f"unsupported joint-state message version {message!r:.80}")
    names, q, dq = message.get("names"), message.get("q"), message.get("dq", [])
    if not isinstance(message.get("arm"), str) or not message["arm"]:
        raise JointStateError("joint-state datagram has no arm name")
    if not isinstance(names, list) or not isinstance(q, list) or len(names) != len(q):
        raise JointStateError("joint-state datagram needs equally long names and q")
    if not isinstance(dq, list) or (dq and len(dq) != len(q)):
        raise JointStateError("joint-state datagram dq must be empty or match q")
    values = [float(value) for value in q + dq]
    if not all(math.isfinite(value) for value in values):
        raise JointStateError("joint-state datagram has non-finite values")
    return message


class UdpJointStateReceiver:
    """Non-blocking receiver; :meth:`poll` drains the socket and keeps the latest per arm."""

    def __init__(self, port: int = DEFAULT_PORT, *, bind: str = "0.0.0.0") -> None:
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((bind, int(port)))
        self._socket.setblocking(False)
        self.port = int(self._socket.getsockname()[1])
        self._latest: dict[str, JointSample] = {}
        self._counts: dict[str, int] = {}
        self.rejected = 0
        self.last_error = ""

    def poll(self) -> int:
        received = 0
        while True:
            try:
                data, address = self._socket.recvfrom(_MAX_DATAGRAM)
            except (BlockingIOError, InterruptedError):
                return received
            now = time.monotonic()
            try:
                message = decode_joint_state(data)
            except JointStateError as error:
                self.rejected += 1
                self.last_error = str(error)
                continue
            arm = str(message["arm"])
            count = self._counts.get(arm, 0) + 1
            self._counts[arm] = count
            q = np.asarray(message["q"], dtype=np.float64)
            dq = np.asarray(message.get("dq") or [], dtype=np.float64)
            self._latest[arm] = JointSample(
                arm=arm,
                names=tuple(str(name) for name in message["names"]),
                q=q,
                dq=dq,
                stamp=float(message.get("stamp", 0.0)),
                seq=int(message.get("seq", 0)),
                received_monotonic=now,
                sender=f"{address[0]}:{address[1]}",
                count=count,
            )
            received += 1

    def latest(self, arm: str) -> JointSample | None:
        return self._latest.get(arm)

    @property
    def arms(self) -> tuple[str, ...]:
        return tuple(sorted(self._latest))

    def close(self) -> None:
        self._socket.close()

    def __enter__(self) -> UdpJointStateReceiver:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def send_joint_state(
    address: tuple[str, int],
    arm: str,
    names: Sequence[str],
    q: Sequence[float],
    dq: Sequence[float] = (),
    *,
    seq: int = 0,
    sock: socket.socket | None = None,
) -> None:
    """Send one datagram (tests and the ``fake-state`` command)."""

    owned = sock is None
    out = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        out.sendto(encode_joint_state(arm, names, q, dq, stamp=time.time(), seq=seq), address)
    finally:
        if owned:
            out.close()


__all__ = [
    "DEFAULT_PORT",
    "MESSAGE_VERSION",
    "JointSample",
    "JointStateError",
    "UdpJointStateReceiver",
    "decode_joint_state",
    "encode_joint_state",
    "send_joint_state",
]
