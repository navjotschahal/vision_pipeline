"""A read-only ROS 1 subscriber for sensor_msgs/JointState, in the standard library only.

This PC has no ROS 1 install and the pipeline needs Python >= 3.11, so instead of rospy
this speaks the two ROS 1 protocols directly:

1. the master's XML-RPC API, to find which node publishes the topic and where
   (``getSystemState``, ``lookupNode``), then the publisher's ``requestTopic``;
2. TCPROS to that publisher: a connection header, then length-prefixed messages.

It never registers with the master and never publishes, so it cannot affect the robot or
other nodes; to them it looks like a ``rostopic echo`` that connected directly. Wire
formats: http://wiki.ros.org/ROS/Master_API, http://wiki.ros.org/ROS/TCPROS,
http://wiki.ros.org/msg (little-endian; strings and arrays carry a uint32 length).
"""

from __future__ import annotations

import contextlib
import http.client
import os
import socket
import struct
import threading
import time
import xmlrpc.client
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray

JOINT_STATE_TYPE = "sensor_msgs/JointState"
JOINT_STATE_MD5 = "3066dcd76a6cfaef579bd0f34173e9fd"


class Ros1Error(RuntimeError):
    """The master or the publisher could not be reached or refused the subscription."""


@dataclass(frozen=True, slots=True)
class JointStateMessage:
    seq: int
    stamp: float
    frame_id: str
    names: tuple[str, ...]
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    effort: NDArray[np.float64]


# ---------------------------------------------------------------------------------------
# Wire format


def encode_header(fields: dict[str, str]) -> bytes:
    body = b"".join(
        struct.pack("<I", len(item)) + item
        for item in (f"{key}={value}".encode() for key, value in fields.items())
    )
    return struct.pack("<I", len(body)) + body


def decode_header(body: bytes) -> dict[str, str]:
    fields: dict[str, str] = {}
    offset = 0
    while offset < len(body):
        (length,) = struct.unpack_from("<I", body, offset)
        offset += 4
        key, _, value = body[offset : offset + length].decode(errors="replace").partition("=")
        fields[key] = value
        offset += length
    return fields


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def take(self, fmt: str) -> tuple[int | float, ...]:
        values = struct.unpack_from(fmt, self.data, self.offset)
        self.offset += struct.calcsize(fmt)
        return values

    def string(self) -> str:
        (length,) = self.take("<I")
        start = self.offset
        self.offset += int(length)
        return self.data[start : self.offset].decode(errors="replace")

    def float64s(self) -> NDArray[np.float64]:
        (count,) = self.take("<I")
        values = np.frombuffer(self.data, dtype="<f8", count=int(count), offset=self.offset)
        self.offset += 8 * int(count)
        return values.astype(np.float64)


def decode_joint_state(data: bytes) -> JointStateMessage:
    reader = _Reader(data)
    seq, secs, nsecs = reader.take("<III")
    frame_id = reader.string()
    (count,) = reader.take("<I")
    names = tuple(reader.string() for _ in range(int(count)))
    position = reader.float64s()
    velocity = reader.float64s()
    effort = reader.float64s()
    return JointStateMessage(
        int(seq), int(secs) + int(nsecs) * 1e-9, frame_id, names, position, velocity, effort
    )


def encode_joint_state(
    names: list[str],
    position: list[float],
    velocity: list[float] | None = None,
    *,
    seq: int = 0,
    stamp: float = 0.0,
    frame_id: str = "",
) -> bytes:
    """Serialise a JointState (tests use it to play a publisher)."""

    def string(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<I", len(raw)) + raw

    def float64s(values: list[float]) -> bytes:
        return struct.pack(f"<I{len(values)}d", len(values), *values)

    secs = int(stamp)
    return (
        struct.pack("<III", seq, secs, int(round((stamp - secs) * 1e9)))
        + string(frame_id)
        + struct.pack("<I", len(names))
        + b"".join(string(name) for name in names)
        + float64s(position)
        + float64s(velocity or [])
        + float64s([])
    )


# ---------------------------------------------------------------------------------------
# Master and publisher lookup


def _call(uri: str, method: str, *args: Any, timeout: float = 3.0) -> list[Any]:
    """One XML-RPC call returning ROS's ``[code, statusMessage, value]`` triple."""

    class _Transport(xmlrpc.client.Transport):
        def make_connection(self, host: Any) -> http.client.HTTPConnection:
            connection = super().make_connection(host)
            connection.timeout = timeout
            return connection

    proxy: Any = xmlrpc.client.ServerProxy(uri, transport=_Transport(), allow_none=True)
    reply = getattr(proxy, method)(*args)
    if not isinstance(reply, list) or len(reply) != 3:
        raise Ros1Error(f"{uri} {method}: malformed reply {reply!r:.80}")
    return reply


def find_publisher(
    master_uri: str, topic: str, caller_id: str, timeout: float = 3.0
) -> tuple[str, str, int]:
    """(publisher node, TCPROS host, port) for ``topic``; raises Ros1Error with a hint."""

    try:
        code, message, state = _call(master_uri, "getSystemState", caller_id, timeout=timeout)
    except (OSError, xmlrpc.client.Error) as error:
        raise Ros1Error(
            f"no ROS master at {master_uri} ({error}); is roscore / the Franka bringup running?"
        ) from error
    if code != 1:
        raise Ros1Error(f"master: {message}")
    publishers = {str(name): [str(n) for n in nodes] for name, nodes in state[0]}
    nodes = publishers.get(topic, [])
    if not nodes:
        similar = sorted(name for name in publishers if "joint_states" in name)
        raise Ros1Error(f"nobody publishes {topic}; joint_states topics: {similar}")
    node = nodes[0]
    code, message, node_uri = _call(master_uri, "lookupNode", caller_id, node, timeout=timeout)
    if code != 1:
        raise Ros1Error(f"master cannot find node {node}: {message}")
    try:
        code, message, protocol = _call(
            str(node_uri), "requestTopic", caller_id, topic, [["TCPROS"]], timeout=timeout
        )
    except (OSError, xmlrpc.client.Error) as error:
        raise Ros1Error(f"publisher {node} at {node_uri} unreachable: {error}") from error
    if code != 1 or not isinstance(protocol, list) or len(protocol) < 3 or protocol[0] != "TCPROS":
        raise Ros1Error(f"publisher {node} refused TCPROS: {message}")
    host, port = str(protocol[1]), int(protocol[2])
    if host == "localhost" or host.startswith("127."):
        # The node advertised a loopback name; it lives on the master's machine.
        host = str(urlparse(master_uri).hostname)
    return node, host, port


def _receive(sock: socket.socket, count: int) -> bytes:
    chunks = []
    while count > 0:
        chunk = sock.recv(count)
        if not chunk:
            raise ConnectionError("publisher closed the connection")
        chunks.append(chunk)
        count -= len(chunk)
    return b"".join(chunks)


def _receive_frame(sock: socket.socket) -> bytes:
    (length,) = struct.unpack("<I", _receive(sock, 4))
    if length > 16_000_000:
        raise ConnectionError(f"implausible frame of {length} bytes")
    return _receive(sock, length)


# ---------------------------------------------------------------------------------------
# Subscriber


class JointStateSubscriber:
    """Keeps the latest JointState of one topic, reconnecting in the background."""

    def __init__(
        self, master_uri: str, topic: str, *, caller_id: str | None = None, retry_s: float = 2.0
    ) -> None:
        self.master_uri = master_uri
        self.topic = topic
        self.caller_id = caller_id or f"/vision_pipeline_calibration_{os.getpid()}"
        self.retry_s = retry_s
        self.status = "connecting"
        self.publisher = ""
        self.count = 0
        self._latest: tuple[JointStateMessage, float] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._socket: socket.socket | None = None
        self._thread = threading.Thread(target=self._run, name=f"ros1 {topic}", daemon=True)
        self._thread.start()

    def latest(self) -> tuple[JointStateMessage, float] | None:
        """The last message and the monotonic time it arrived, or None."""

        with self._lock:
            return self._latest

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                node, host, port = find_publisher(self.master_uri, self.topic, self.caller_id)
                self.publisher = f"{node} at {host}:{port}"
                with socket.create_connection((host, port), timeout=3.0) as sock:
                    self._socket = sock
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock.sendall(
                        encode_header(
                            {
                                "callerid": self.caller_id,
                                "topic": self.topic,
                                "type": JOINT_STATE_TYPE,
                                "md5sum": JOINT_STATE_MD5,
                                "tcp_nodelay": "1",
                            }
                        )
                    )
                    reply = decode_header(_receive_frame(sock))
                    if "error" in reply:
                        raise Ros1Error(f"publisher refused: {reply['error']}")
                    sock.settimeout(5.0)
                    self.status = "streaming"
                    while not self._stop.is_set():
                        message = decode_joint_state(_receive_frame(sock))
                        with self._lock:
                            self._latest = (message, time.monotonic())
                            self.count += 1
            except (Ros1Error, OSError, ConnectionError, struct.error) as error:
                if self._stop.is_set():
                    break
                self.status = str(error)
            finally:
                self._socket = None
            self._stop.wait(self.retry_s)

    def close(self) -> None:
        self._stop.set()
        sock = self._socket
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        self._thread.join(timeout=2.0)


__all__ = [
    "JOINT_STATE_MD5",
    "JOINT_STATE_TYPE",
    "JointStateMessage",
    "JointStateSubscriber",
    "Ros1Error",
    "decode_joint_state",
    "encode_joint_state",
    "find_publisher",
]
