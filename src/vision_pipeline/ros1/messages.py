"""ROS 1 message decoding from the definition text, and encoders for what we publish.

A ROS 1 publisher sends its full message definition (``message_definition``) in the
TCPROS connection header, dependencies included. :class:`Decoder` parses that text once,
so any message type (``franka_msgs/FrankaState``, ``std_msgs/Float64MultiArray``, ...)
decodes into a dict without generated code. Serialization rules (http://wiki.ros.org/msg):
little-endian; ``string`` and variable arrays carry a uint32 length, fixed arrays do not;
``time``/``duration`` are two 32-bit integers; ``Header`` means ``std_msgs/Header``.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

_STRUCT = {
    "bool": "B", "int8": "b", "uint8": "B", "byte": "b", "char": "B",
    "int16": "h", "uint16": "H", "int32": "i", "uint32": "I",
    "int64": "q", "uint64": "Q", "float32": "f", "float64": "d",
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class _Field:
    name: str
    type: str
    array: int | None  # None: scalar, -1: variable length, n: fixed length n


def _parse_fields(text: str) -> list[_Field]:
    fields = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        type_token, rest = line.split(None, 1)
        if "=" in rest:  # constant, not serialised
            continue
        match = re.fullmatch(r"([\w/]+)(\[(\d*)\])?", type_token)
        if match is None:
            raise ValueError(f"cannot parse field {raw!r}")
        base, bracket, size = match.groups()
        array = None if bracket is None else (int(size) if size else -1)
        fields.append(_Field(rest.split()[0], base, array))
    return fields


class Decoder:
    """Decodes one message type from its full definition text."""

    def __init__(self, definition: str, message_type: str) -> None:
        sections = re.split(r"\n=+\n", definition)
        self.message_type = message_type
        self._types: dict[str, list[_Field]] = {message_type: _parse_fields(sections[0])}
        for section in sections[1:]:
            header, _, body = section.strip().partition("\n")
            if not header.startswith("MSG:"):
                raise ValueError(f"unexpected section header {header!r}")
            self._types[header[4:].strip()] = _parse_fields(body)

    def _resolve(self, name: str, package: str) -> str:
        if name == "Header":
            return "std_msgs/Header"
        if "/" in name or name in _STRUCT or name in ("string", "time", "duration"):
            return name
        return f"{package}/{name}"

    def decode(self, data: bytes) -> dict[str, Any]:
        value, offset = self._decode(self.message_type, data, 0)
        if offset != len(data):
            raise ValueError(f"{self.message_type}: {len(data) - offset} bytes left over")
        return value  # type: ignore[no-any-return]

    def _decode(self, type_name: str, data: bytes, offset: int) -> tuple[Any, int]:
        if type_name in _STRUCT:
            (value,) = struct.unpack_from("<" + _STRUCT[type_name], data, offset)
            return value, offset + struct.calcsize(_STRUCT[type_name])
        if type_name == "string":
            (length,) = struct.unpack_from("<I", data, offset)
            start = offset + 4
            return data[start : start + length].decode(errors="replace"), start + length
        if type_name in ("time", "duration"):
            secs, nsecs = struct.unpack_from(
                "<ii" if type_name == "duration" else "<II", data, offset
            )
            return secs + nsecs * 1e-9, offset + 8
        package = type_name.split("/")[0]
        try:
            fields = self._types[type_name]
        except KeyError as error:
            raise ValueError(f"definition lacks {type_name}") from error
        out: dict[str, Any] = {}
        for field in fields:
            kind = self._resolve(field.type, package)
            if field.array is None:
                out[field.name], offset = self._decode(kind, data, offset)
                continue
            count = field.array
            if count < 0:
                (count,) = struct.unpack_from("<I", data, offset)
                offset += 4
            if kind in _STRUCT:
                dtype = np.dtype("<" + _STRUCT[kind])
                out[field.name] = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
                offset += dtype.itemsize * count
            else:
                items = []
                for _ in range(count):
                    item, offset = self._decode(kind, data, offset)
                    items.append(item)
                out[field.name] = items
        return out, offset


# ---------------------------------------------------------------------------------------
# Messages we publish. md5sums from the ROS 1 message packages; a subscriber states its
# own md5sum when it connects, and node.Publication refuses a mismatch.

POSE_STAMPED = "geometry_msgs/PoseStamped"
POSE_STAMPED_MD5 = "d3812c3cbc69362b77dc0b19b345f8f5"
POSE_STAMPED_DEFINITION = (
    "Header header\nPose pose\n"
    "================================================================================\n"
    "MSG: std_msgs/Header\nuint32 seq\ntime stamp\nstring frame_id\n"
    "================================================================================\n"
    "MSG: geometry_msgs/Pose\nPoint position\nQuaternion orientation\n"
    "================================================================================\n"
    "MSG: geometry_msgs/Point\nfloat64 x\nfloat64 y\nfloat64 z\n"
    "================================================================================\n"
    "MSG: geometry_msgs/Quaternion\nfloat64 x\nfloat64 y\nfloat64 z\nfloat64 w\n"
)
BOOL = "std_msgs/Bool"
BOOL_MD5 = "8b94c1b53db61fb6aed406028ad6332a"
BOOL_DEFINITION = "bool data\n"


def _header(seq: int, stamp: float, frame_id: str) -> bytes:
    secs = int(stamp)
    raw = frame_id.encode()
    return (
        struct.pack("<III", seq, secs, int((stamp - secs) * 1e9))
        + struct.pack("<I", len(raw))
        + raw
    )


def encode_pose_stamped(
    position: Any, quaternion_xyzw: Any, *, frame_id: str, seq: int = 0, stamp: float = 0.0
) -> bytes:
    p = [float(v) for v in position]
    q = [float(v) for v in quaternion_xyzw]
    return _header(seq, stamp, frame_id) + struct.pack("<7d", *p, *q)


def encode_bool(value: bool) -> bytes:
    return struct.pack("<B", 1 if value else 0)


__all__ = [
    "BOOL",
    "BOOL_DEFINITION",
    "BOOL_MD5",
    "POSE_STAMPED",
    "POSE_STAMPED_DEFINITION",
    "POSE_STAMPED_MD5",
    "Decoder",
    "encode_bool",
    "encode_pose_stamped",
]
