"""A minimal ROS 1 node in the standard library: subscribe to any type, publish a few.

Subscribing (:class:`TopicSubscriber`) asks the master who publishes, connects to that
node over TCPROS with md5sum ``*`` (accepted by roscpp and rospy publishers), and keeps
the raw bytes of the newest message. Decoding happens only when asked, with the
definition the publisher sent, so a 1 kHz state stream costs little.

Publishing (:class:`Ros1Node.advertise`) is what rospy does: this process runs a small
XML-RPC server (the node API; subscribers call ``requestTopic`` on it) and a TCPROS
server, and registers with the master, which tells the subscribing nodes. Every
subscriber that connects states the md5sum it expects; a mismatch with ours is refused,
so a wrong encoder can never reach a controller. ``close`` unregisters.
"""

from __future__ import annotations

import contextlib
import os
import socket
import struct
import threading
import time
import xmlrpc.client
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse
from xmlrpc.server import SimpleXMLRPCRequestHandler, SimpleXMLRPCServer

from .messages import Decoder
from .tcpros import Ros1Error, _call, _receive_frame, decode_header, encode_header, find_publisher

# ---------------------------------------------------------------------------------------
# Subscriber


class TopicSubscriber:
    """Newest message of one topic, any type; reconnects in the background."""

    def __init__(
        self,
        master_uri: str,
        topic: str,
        message_type: str,
        *,
        caller_id: str | None = None,
        retry_s: float = 1.0,
    ) -> None:
        self.master_uri = master_uri
        self.topic = topic
        self.message_type = message_type
        self.caller_id = caller_id or f"/vision_pipeline_{os.getpid()}"
        self.retry_s = retry_s
        self.status = "connecting"
        self.count = 0
        self._decoder: Decoder | None = None
        self._latest: tuple[bytes, float] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._socket: socket.socket | None = None
        self._thread = threading.Thread(target=self._run, name=f"ros1 {topic}", daemon=True)
        self._thread.start()

    def latest(self) -> tuple[dict[str, Any], float] | None:
        """The newest message decoded, and its arrival time (monotonic), or None."""

        with self._lock:
            latest, decoder = self._latest, self._decoder
        if latest is None or decoder is None:
            return None
        return decoder.decode(latest[0]), latest[1]

    def age_s(self) -> float:
        with self._lock:
            return float("inf") if self._latest is None else time.monotonic() - self._latest[1]

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                _, host, port = find_publisher(self.master_uri, self.topic, self.caller_id)
                with socket.create_connection((host, port), timeout=3.0) as sock:
                    self._socket = sock
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock.sendall(
                        encode_header(
                            {
                                "callerid": self.caller_id,
                                "topic": self.topic,
                                "type": self.message_type,
                                "md5sum": "*",
                                "tcp_nodelay": "1",
                            }
                        )
                    )
                    reply = decode_header(_receive_frame(sock))
                    if "error" in reply:
                        raise Ros1Error(f"publisher refused: {reply['error']}")
                    definition = reply.get("message_definition", "")
                    if not definition:
                        raise Ros1Error(f"{self.topic}: publisher sent no message_definition")
                    decoder = Decoder(definition, reply.get("type", self.message_type))
                    with self._lock:
                        self._decoder = decoder
                    sock.settimeout(5.0)
                    self.status = "streaming"
                    while not self._stop.is_set():
                        frame = _receive_frame(sock)
                        with self._lock:
                            self._latest = (frame, time.monotonic())
                            self.count += 1
            except (Ros1Error, OSError, ConnectionError, ValueError, struct.error) as error:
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


# ---------------------------------------------------------------------------------------
# Publisher


class Publication:
    def __init__(
        self,
        node: Ros1Node,
        topic: str,
        message_type: str,
        md5sum: str,
        definition: str,
        latch: bool,
    ) -> None:
        self.node = node
        self.topic = topic
        self.message_type = message_type
        self.md5sum = md5sum
        self.definition = definition
        self.latch = latch
        self.refused: list[str] = []
        self._connections: list[socket.socket] = []
        self._last: bytes | None = None
        self._lock = threading.Lock()
        self._seq = 0

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._connections)

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _accept(self, sock: socket.socket, header: dict[str, str]) -> None:
        wanted = header.get("md5sum", "*")
        if wanted not in ("*", self.md5sum):
            message = (
                f"{self.topic}: subscriber {header.get('callerid')} expects md5 {wanted}, "
                f"we encode {self.md5sum} ({self.message_type})"
            )
            self.refused.append(message)
            sock.sendall(encode_header({"error": message}))
            sock.close()
            return
        sock.sendall(
            encode_header(
                {
                    "callerid": self.node.caller_id,
                    "topic": self.topic,
                    "type": self.message_type,
                    "md5sum": self.md5sum,
                    "message_definition": self.definition,
                    "latching": "1" if self.latch else "0",
                }
            )
        )
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(1.0)
        with self._lock:
            self._connections.append(sock)
            last = self._last if self.latch else None
        if last is not None:
            self._send(sock, last)

    def _send(self, sock: socket.socket, frame: bytes) -> bool:
        try:
            sock.sendall(frame)
            return True
        except OSError:
            return False

    def publish(self, payload: bytes) -> int:
        """Send one serialized message to every subscriber; returns how many got it."""

        frame = struct.pack("<I", len(payload)) + payload
        with self._lock:
            self._last = frame
            connections = list(self._connections)
        dead = [sock for sock in connections if not self._send(sock, frame)]
        if dead:
            with self._lock:
                for sock in dead:
                    with contextlib.suppress(ValueError):
                        self._connections.remove(sock)
                    with contextlib.suppress(OSError):
                        sock.close()
        return len(connections) - len(dead)

    def close(self) -> None:
        with self._lock:
            connections, self._connections = self._connections, []
        for sock in connections:
            with contextlib.suppress(OSError):
                sock.close()


class _QuietHandler(SimpleXMLRPCRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return None


class Ros1Node:
    """Node API + TCPROS server of this process, for publishing to a ROS 1 graph."""

    def __init__(
        self,
        master_uri: str,
        name: str = "vision_pipeline",
        *,
        xmlrpc_port: int = 0,
        tcpros_port: int = 0,
    ) -> None:
        """Ports 0 pick free ones; fixed ports let a firewall admit only the robot's PC."""

        self.master_uri = master_uri
        self.caller_id = f"/{name}_{os.getpid()}"
        self.host = _address_toward(master_uri)
        self._publications: dict[str, Publication] = {}
        self._xmlrpc = SimpleXMLRPCServer(
            ("0.0.0.0", xmlrpc_port),
            requestHandler=_QuietHandler,
            logRequests=False,
            allow_none=True,
        )
        for function in self._node_api():
            self._xmlrpc.register_function(function)
        self.uri = f"http://{self.host}:{self._xmlrpc.server_address[1]}/"
        self._tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._tcp.bind(("0.0.0.0", tcpros_port))
        self._tcp.listen(8)
        self.tcp_port = int(self._tcp.getsockname()[1])
        self._closed = threading.Event()
        threading.Thread(
            target=self._xmlrpc.serve_forever, name="ros1 node api", daemon=True
        ).start()
        threading.Thread(target=self._serve_tcpros, name="ros1 tcpros", daemon=True).start()

    def _node_api(self) -> list[Callable[..., list[Any]]]:
        def requestTopic(caller_id: str, topic: str, protocols: list[Any]) -> list[Any]:  # noqa: N802
            if topic not in self._publications:
                return [-1, f"not a publisher of {topic}", []]
            return [1, "ready", ["TCPROS", self.host, self.tcp_port]]

        def getPid(caller_id: str) -> list[Any]:  # noqa: N802
            return [1, "", os.getpid()]

        def getMasterUri(caller_id: str) -> list[Any]:  # noqa: N802
            return [1, "", self.master_uri]

        def getPublications(caller_id: str) -> list[Any]:  # noqa: N802
            return [1, "", [[t, p.message_type] for t, p in self._publications.items()]]

        def getSubscriptions(caller_id: str) -> list[Any]:  # noqa: N802
            return [1, "", []]

        def getBusStats(caller_id: str) -> list[Any]:  # noqa: N802
            return [1, "", [[], [], []]]

        def getBusInfo(caller_id: str) -> list[Any]:  # noqa: N802
            return [1, "", []]

        def publisherUpdate(caller_id: str, topic: str, publishers: list[str]) -> list[Any]:  # noqa: N802
            return [1, "", 0]

        def paramUpdate(caller_id: str, key: str, value: Any) -> list[Any]:  # noqa: N802
            return [1, "", 0]

        def shutdown(caller_id: str, message: str = "") -> list[Any]:
            return [1, "", 0]

        return [
            requestTopic, getPid, getMasterUri, getPublications, getSubscriptions,
            getBusStats, getBusInfo, publisherUpdate, paramUpdate, shutdown,
        ]  # fmt: skip

    def _serve_tcpros(self) -> None:
        while not self._closed.is_set():
            try:
                sock, _ = self._tcp.accept()
            except OSError:
                return
            threading.Thread(target=self._handshake, args=(sock,), daemon=True).start()

    def _handshake(self, sock: socket.socket) -> None:
        try:
            sock.settimeout(3.0)
            header = decode_header(_receive_frame(sock))
            publication = self._publications.get(header.get("topic", ""))
            if publication is None:
                sock.sendall(encode_header({"error": f"no publication {header.get('topic')}"}))
                sock.close()
                return
            publication._accept(sock, header)
        except (OSError, ConnectionError, struct.error):
            with contextlib.suppress(OSError):
                sock.close()

    def advertise(
        self, topic: str, message_type: str, md5sum: str, definition: str, *, latch: bool = False
    ) -> Publication:
        publication = Publication(self, topic, message_type, md5sum, definition, latch)
        self._publications[topic] = publication
        try:
            code, message, _ = _call(
                self.master_uri, "registerPublisher", self.caller_id, topic, message_type, self.uri
            )
        except (OSError, xmlrpc.client.Error) as error:
            raise Ros1Error(f"cannot register {topic} with {self.master_uri}: {error}") from error
        if code != 1:
            raise Ros1Error(f"master refused {topic}: {message}")
        return publication

    def close(self) -> None:
        self._closed.set()
        for topic, publication in list(self._publications.items()):
            with contextlib.suppress(OSError, xmlrpc.client.Error, Ros1Error):
                _call(self.master_uri, "unregisterPublisher", self.caller_id, topic, self.uri)
            publication.close()
        self._publications.clear()
        self._xmlrpc.shutdown()
        self._xmlrpc.server_close()
        with contextlib.suppress(OSError):
            self._tcp.close()


def _address_toward(master_uri: str) -> str:
    """The local address the master's machine reaches us on (the route to the master)."""

    host = urlparse(master_uri).hostname or "127.0.0.1"
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((host, 9))
        return str(probe.getsockname()[0])


__all__ = ["Publication", "Ros1Node", "TopicSubscriber"]
