import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from vision_pipeline.calibration.cloud_registration import RegistrationView, register_views
from vision_pipeline.calibration.coarse_registration import level_frame, table_plane_from_points
from vision_pipeline.calibration.hand_eye import invert_transform, make_transform
from vision_pipeline.calibration.joint_state_udp import (
    JointStateError,
    UdpJointStateReceiver,
    decode_joint_state,
    encode_joint_state,
    send_joint_state,
)
from vision_pipeline.calibration.openarm_cpf import transform_difference

REPO = Path(__file__).resolve().parents[1]
FRANKA_RIG = REPO / "configs" / "calibration" / "registration" / "franka_bimanual.yaml"
MENAGERIE = Path("~/Desktop/work/cpf/mujoco_menagerie").expanduser()
FRANKA_MODELS = (
    MENAGERIE / "franka_emika_panda" / "panda_nohand.xml",
    MENAGERIE / "franka_fr3" / "fr3.xml",
)
OPENARM_SCENE = Path(
    "~/Desktop/work/cpf/src/sim/assets/scene_sim_openarm_bimanual.xml"
).expanduser()
needs_franka = pytest.mark.skipif(
    not all(path.is_file() for path in FRANKA_MODELS), reason="Menagerie Franka models missing"
)
needs_openarm = pytest.mark.skipif(not OPENARM_SCENE.is_file(), reason="CPF OpenArm scene missing")
K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------- joint state


def test_joint_state_datagram_round_trip_and_reordering():
    names = [f"panda_joint{k}" for k in range(1, 8)] + ["panda_finger_joint1"]
    q = [0.1 * k for k in range(8)]
    with UdpJointStateReceiver(0, bind="127.0.0.1") as receiver:
        send_joint_state(("127.0.0.1", receiver.port), "right", names, q, [0.0] * 8, seq=3)
        for _ in range(200):
            if receiver.poll():
                break
        sample = receiver.latest("right")
        assert sample is not None and sample.seq == 3 and sample.age_ms() < 1000
        wanted = ["panda_joint7", "panda_joint1"]
        got_q, got_dq = sample.select(wanted)
        np.testing.assert_allclose(got_q, [0.6, 0.0])
        np.testing.assert_allclose(got_dq, [0.0, 0.0])
        with pytest.raises(JointStateError, match="state_joints"):
            sample.select(["joint1"])
        assert receiver.latest("left") is None


def test_bad_datagrams_are_rejected():
    with pytest.raises(JointStateError):
        decode_joint_state(b"not json")
    with pytest.raises(JointStateError):
        decode_joint_state(encode_joint_state("a", ["j1", "j2"], [0.0], []))
    with pytest.raises(JointStateError):
        decode_joint_state(encode_joint_state("a", ["j1"], [float("nan")], []))


# --------------------------------------------------------------------------- geometry


def _look_at(position, target, roll_deg=0.0):
    position, target = np.asarray(position, float), np.asarray(target, float)
    z = target - position
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rotation = np.column_stack((x, y, z))
    roll = math.radians(roll_deg)
    spin = np.array(
        [[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]]
    )
    return make_transform(rotation @ spin, position)


def test_level_frame_recovers_height_and_tilt():
    camera = _look_at([1.6, 0.2, 0.5], [0.0, 0.0, 0.2], roll_deg=4.0)
    table = 0.03
    corners = np.array(
        [[0.5, 0.0, table], [0.7, 0.1, table], [0.6, -0.2, table], [0.4, 0.3, table]]
    )
    corners_camera = (corners - camera[:3, 3]) @ camera[:3, :3]
    plane = table_plane_from_points(corners_camera, table)
    gravity_from_camera = level_frame(plane)
    np.testing.assert_allclose(gravity_from_camera[2, 3], camera[2, 3], atol=1e-9)
    np.testing.assert_allclose(gravity_from_camera[2, :3], camera[2, :3], atol=1e-9)


def _plane_patch(normal_axis, offset, a_range, b_range, step):
    a = np.arange(*a_range, step)
    b = np.arange(*b_range, step)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    flat = np.full(aa.size, offset)
    columns = {"x": (flat, aa.ravel(), bb.ravel()), "y": (aa.ravel(), flat, bb.ravel())}
    columns["z"] = (aa.ravel(), bb.ravel(), flat)
    return np.column_stack(columns[normal_axis])


def _render(points_world, world_from_camera, shape=(480, 640), noise=0.0, seed=0):
    camera = (points_world - world_from_camera[:3, 3]) @ world_from_camera[:3, :3]
    camera = camera[camera[:, 2] > 0.1]
    u = np.rint(K[0, 0] * camera[:, 0] / camera[:, 2] + K[0, 2]).astype(int)
    v = np.rint(K[1, 1] * camera[:, 1] / camera[:, 2] + K[1, 2]).astype(int)
    inside = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    flat = v[inside] * shape[1] + u[inside]
    depth = np.full(shape[0] * shape[1], np.inf)
    np.minimum.at(depth, flat, camera[inside, 2])
    depth[~np.isfinite(depth)] = 0.0
    depth = depth.reshape(shape)
    if noise:
        rng = np.random.default_rng(seed)
        valid = depth > 0
        depth[valid] += rng.normal(0.0, noise, valid.sum()) * depth[valid] ** 2
    return depth.astype(np.float32)


def test_free_plane_height_removes_a_wrong_table_height():
    # A staircase object (normals along every axis) plus a plate 25 mm below z = 0.
    rng = np.random.default_rng(1)
    faces = [
        _plane_patch("z", 0.30, (0.0, 0.3), (0.0, 0.3), 0.01),
        _plane_patch("x", 0.30, (0.0, 0.3), (0.0, 0.3), 0.01),
        _plane_patch("y", 0.00, (0.0, 0.3), (0.0, 0.3), 0.01),
        _plane_patch("z", 0.15, (0.3, 0.5), (0.0, 0.3), 0.01),
        _plane_patch("x", 0.50, (0.0, 0.3), (0.0, 0.15), 0.01),
    ]
    normals = [np.array(n, float) for n in ([0, 0, 1], [1, 0, 0], [0, -1, 0], [0, 0, 1], [1, 0, 0])]
    model = np.concatenate(faces)
    model_normals = np.concatenate(
        [np.tile(n, (f.shape[0], 1)) for f, n in zip(faces, normals, strict=True)]
    )
    truth = _look_at([1.4, -0.9, 0.8], [0.25, 0.15, 0.15])
    depth_points = (model - truth[:3, 3]) @ truth[:3, :3] + rng.normal(0, 0.001, model.shape)
    plate = np.array(
        [[0.8, 0.4, -0.025], [0.9, 0.4, -0.025], [0.8, 0.6, -0.025], [0.9, 0.6, -0.025]]
    )
    plate_camera = (plate - truth[:3, 3]) @ truth[:3, :3]
    start = make_transform(truth[:3, :3], truth[:3, 3] + [0.01, -0.008, 0.01])
    results = {}
    for label, height in (("fixed", 0.0), ("free", None)):
        view = RegistrationView("v", depth_points, model, model_normals, plate_camera, height)
        results[label] = register_views(
            [view], start, prior_translation_m=None, prior_rotation_deg=None
        )
    mm_free, deg_free = transform_difference(results["free"].world_from_camera, truth)
    mm_fixed, deg_fixed = transform_difference(results["fixed"].world_from_camera, truth)
    assert mm_free < 2.0 and deg_free < 0.2
    assert abs(results["free"].plane_height_m + 0.025) < 0.002
    assert mm_fixed > 3 * mm_free  # the wrong known height pulls the fixed solve


# --------------------------------------------------------------------------- end to end

RIGHT_VIEWS = [
    (0.3, -0.4, 0.1, -2.0, 0.2, 1.8, 0.5),
    (-0.5, 0.3, 0.3, -1.4, 0.5, 2.0, -0.3),
]
LEFT_VIEWS = [
    (-0.4, 0.2, -0.2, -1.6, -0.3, 2.2, 1.0),
    (0.6, -0.6, 0.0, -2.3, 0.1, 1.6, 0.2),
]


@needs_franka
@pytest.mark.parametrize("plate_visible", [True, False], ids=["plate", "table-from-depth"])
def test_franka_camera_found_without_initial_estimate(tmp_path, plate_visible):
    from vision_pipeline.apps.openarm_hand_eye import pattern_from_record
    from vision_pipeline.apps.openarm_model_calibration import CapturedView, RegistrationSession
    from vision_pipeline.apps.robot_model_calibration import (
        SESSION_SCHEMA,
        build_parser,
        solve_session,
    )
    from vision_pipeline.calibration.registration_rig import load_registration_rig

    raw = yaml.safe_load(FRANKA_RIG.read_text())
    raw["calibration_dir"] = str(tmp_path / "calibrations")
    rig_path = tmp_path / "franka_bimanual.yaml"  # the file name must match `rig`
    rig_path.write_text(yaml.safe_dump(raw))
    rig = load_registration_rig(rig_path)
    model = rig.surface_model()
    pattern = pattern_from_record(rig.plate)

    truth = _look_at([1.75, 0.18, 0.42], [0.15, 0.0, 0.35], roll_deg=2.0)
    table_z = -0.025  # table top below the arm bases (rails), plate height unknown to the solver
    clutter = np.concatenate(
        [
            _plane_patch("z", table_z, (-0.5, 1.3), (-1.3, 1.3), 0.006),
            _plane_patch("x", -0.55, (-2.0, 2.0), (-0.8, 1.6), 0.008),  # back wall
            _plane_patch("x", 0.35, (-1.05, -0.65), (0.25, 0.75), 0.005),  # monitor
            _plane_patch("z", -0.78, (-0.5, 2.5), (-2.0, 2.0), 0.01),  # floor
        ]
    )
    plate_pose = make_transform(
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), [0.75, 0.05, table_z]
    )
    camera_from_target = invert_transform(truth) @ plate_pose
    ids = np.arange(pattern.object_points.shape[0])

    header = {
        "schema": SESSION_SCHEMA,
        "rig": str(rig_path),
        "arms": ["right", "left"],
        "world_frame": rig.reference_frame,
        "camera_frame": rig.camera_frame,
        "arm_models": {
            name: {"reference_from_base": rig.arm(name).reference_from_base.tolist()}
            for name in ("right", "left")
        },
        "camera": {
            "serial": rig.camera_serial,
            "width": 640,
            "height": 480,
            "camera_matrix": K.tolist(),
        },
        "board": {**pattern.record(), "height_mm": None},
    }
    session = RegistrationSession(tmp_path / "session", header)
    for index, (right, left) in enumerate(zip(RIGHT_VIEWS, LEFT_VIEWS, strict=True)):
        joints = {"right": np.array(right), "left": np.array(left)}
        robot = model.surface(joints, ["right_base", "right", "left_base", "left"]).points
        depth = _render(np.concatenate([robot, clutter]), truth, noise=0.002, seed=index)
        session.add(
            CapturedView(
                name=session.next_name(),
                depth=depth,
                color=np.zeros((480, 640, 3), np.uint8),
                joints={
                    name: dict(zip(rig.arm(name).model_joints, q.tolist(), strict=True))
                    for name, q in joints.items()
                },
                hands={},
                board={"ids": ids.tolist(), "camera_from_target": camera_from_target.tolist()}
                if plate_visible
                else None,
                frames_averaged=1,
                depth_valid_fraction=float(np.mean(depth > 0)),
            )
        )

    args = build_parser().parse_args(
        ["solve", "--session", str(session.directory), "--candidates", "3", "--iterations", "30"]
    )
    record = solve_session(session.directory, args)
    assert record is not None
    solved = np.asarray(record["world_from_camera"])
    mm, deg = transform_difference(solved, truth)
    assert mm < 8.0 and deg < 0.4, (mm, deg)
    source = "plate" if plate_visible else "depth"
    assert record["initial_estimate"] == f"search (table level from the {source})"
    assert record["plane_points"] == 0  # the plate only localises; ICP fits the robot
    for name in ("right", "left"):
        assert record["per_arm"][name]["translation_mm"] < 15.0
        base = np.asarray(record["camera_in_arm_base"][name]["base_from_camera"])
        expected = invert_transform(rig.arm(name).reference_from_base) @ truth
        assert transform_difference(base, expected)[0] < 8.0
    saved = json.loads((tmp_path / "calibrations" / "current.json").read_text())
    assert saved["schema"] == "robot-model-registration-v1"


# --------------------------------------------------------------------------- ROS 1 bridge


def test_ros1_bridge_datagrams_match_the_receiver(monkeypatch):
    """Run the bridge script against stub rospy/sensor_msgs and decode what it sends."""

    import importlib.util
    import sys
    import types

    callbacks = []
    rospy = types.ModuleType("rospy")
    rospy.init_node = lambda *a, **k: None
    rospy.Subscriber = lambda topic, kind, callback, **k: callbacks.append((topic, callback))
    rospy.loginfo = rospy.logwarn = lambda *a, **k: None
    rospy.logwarn_throttle = lambda *a, **k: None
    rospy.is_shutdown = lambda: True
    sensor_msgs = types.ModuleType("sensor_msgs")
    sensor_msgs_msg = types.ModuleType("sensor_msgs.msg")
    sensor_msgs_msg.JointState = object
    sensor_msgs.msg = sensor_msgs_msg
    for name, module in (
        ("rospy", rospy),
        ("sensor_msgs", sensor_msgs),
        ("sensor_msgs.msg", sensor_msgs_msg),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        "ros1_joint_state_bridge", REPO / "scripts" / "ros1_joint_state_bridge.py"
    )
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)

    class Stamp:
        def to_sec(self):
            return 12.5

    class Message:
        header = types.SimpleNamespace(stamp=Stamp())
        name = [f"panda_joint{k}" for k in range(1, 8)]
        position = [0.1 * k for k in range(7)]
        velocity = [0.0] * 7

    with UdpJointStateReceiver(0, bind="127.0.0.1") as receiver:
        monkeypatch.setattr(
            sys,
            "argv",
            ["bridge", "--to", f"127.0.0.1:{receiver.port}", "right=/franka_right/js", "__name:=x"],
        )
        bridge.main()
        assert [topic for topic, _ in callbacks] == ["/franka_right/js"]
        callbacks[0][1](Message())
        for _ in range(200):
            if receiver.poll():
                break
        sample = receiver.latest("right")
    assert sample is not None and sample.stamp == 12.5 and sample.seq == 1
    np.testing.assert_allclose(sample.select(Message.name)[0], Message.position)


# --------------------------------------------------------------------------- configuration


def _write(path, text):
    path.write_text(text)
    return path


def test_misspelt_key_is_rejected_with_file_and_key(tmp_path):
    from vision_pipeline.calibration.robot_description import load_robot_description
    from vision_pipeline.config import ConfigError

    robot = yaml.safe_load((REPO / "configs" / "robots" / "franka_panda.yaml").read_text())
    robot["model"]["flange_bdy"] = robot["model"].pop("flange_body")
    path = _write(tmp_path / "franka_panda.yaml", yaml.safe_dump(robot))
    with pytest.raises(ConfigError, match=r"model.*flange_body.*is required|flange_bdy"):
        load_robot_description(path)


def test_rig_name_must_match_file_and_robot_must_exist(tmp_path):
    from vision_pipeline.calibration.registration_rig import load_registration_rig
    from vision_pipeline.config import ConfigError

    raw = yaml.safe_load(FRANKA_RIG.read_text())
    with pytest.raises(ConfigError, match="file is named"):
        load_registration_rig(_write(tmp_path / "other.yaml", yaml.safe_dump(raw)))
    raw["arms"]["right"]["robot"] = "franka_fr4"
    with pytest.raises(ConfigError, match="no robot 'franka_fr4'.*franka_fr3"):
        load_registration_rig(_write(tmp_path / "franka_bimanual.yaml", yaml.safe_dump(raw)))


def test_transport_keys_are_checked_per_transport(tmp_path):
    from vision_pipeline.calibration.registration_rig import load_registration_rig
    from vision_pipeline.config import ConfigError

    raw = yaml.safe_load(FRANKA_RIG.read_text())
    raw["arms"]["left"]["state"]["shm_index"] = 1  # a cpf_shm key on a udp rig
    with pytest.raises(ConfigError, match=r"arms.left.state: unknown key.*shm_index"):
        load_registration_rig(_write(tmp_path / "franka_bimanual.yaml", yaml.safe_dump(raw)))
    raw["arms"]["left"]["state"].pop("shm_index")
    raw["joint_state"]["transport"] = "ros7"
    with pytest.raises(ConfigError, match="transport: must be one of"):
        load_registration_rig(_write(tmp_path / "franka_bimanual.yaml", yaml.safe_dump(raw)))


@needs_franka
@needs_openarm
@pytest.mark.parametrize("rig_name", ["franka_bimanual", "openarm_v1_bimanual"])
def test_shipped_rigs_validate(rig_name, capsys):
    from vision_pipeline.apps.robot_model_calibration import main

    assert main(["--rig", rig_name, "rig"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("OK")


@needs_openarm
def test_openarm_robot_files_reproduce_the_openarm_model():
    """The generic config describes the OpenArm exactly as the OpenArm-only model does."""

    from vision_pipeline.calibration.model_cloud import RobotSurfaceModel
    from vision_pipeline.calibration.registration_rig import load_registration_rig

    rig = load_registration_rig("openarm_v1_bimanual")
    generic = rig.surface_model()
    legacy = RobotSurfaceModel(OPENARM_SCENE)
    q = {
        "right": np.array([0.3, 0.5, 0.1, 1.0, 0.2, 0.1, 0.3]),
        "left": np.array([-0.3, -0.5, 0.1, 1.2, -0.2, 0.1, 0.2]),
    }
    flat = {}
    for name, angles in q.items():
        flat.update(zip(rig.arm(name).model_joints, angles, strict=True))
    a = legacy.surface(flat, ["body", "right", "left"])
    b = generic.surface(q, ["right_base", "right", "left_base", "left"])
    # Same mesh parts, same number of samples; the random samples themselves differ.
    assert sorted(np.unique(a.geom_ids)) == sorted(np.unique(b.geom_ids))
    assert a.count == b.count
    # Every generic sample lies on the legacy model's posed surface and vice versa.
    from scipy.spatial import cKDTree

    for one, other in ((a.points, b.points), (b.points, a.points)):
        distance, _ = cKDTree(other).query(one)
        assert np.percentile(distance, 99) < 0.006 and distance.max() < 0.02


def test_cpf_shared_memory_source_maps_slots_and_reports_faults():
    from types import SimpleNamespace

    from vision_pipeline.calibration.joint_state_sources import CpfSharedMemorySource

    def state(q, fault=0, cycles=10):
        return SimpleNamespace(
            q=np.asarray(q, float), dq=np.zeros(len(q)), age_ms=2.0, cycles=cycles,
            fault=fault, publishing=cycles > 0,
        )  # fmt: skip

    slots = {0: state([0.1] * 7), 1: state([0.2] * 7, fault=3)}
    reader = SimpleNamespace(
        read=lambda index: slots.get(index),
        why_not_publishing=lambda s, arm: f"{arm}: not publishing",
        close=lambda: None,
    )
    arms = {"right": {"shm_index": 0, "joint_count": 7}, "left": {"shm_index": 1, "joint_count": 7}}
    source = CpfSharedMemorySource({"shm_name": "/openarm", "hw_dir": "/x"}, arms, reader=reader)
    reading, why = source.read("right")
    assert reading is not None and why == "" and reading.source == "shm /openarm[0]"
    np.testing.assert_allclose(reading.q, 0.1)
    assert source.read("left") == (None, "left: driver fault 3")
    slots[0] = state([0.1] * 6)
    assert "6 joints" in source.read("right")[1]


# --------------------------------------------------------------------------- ROS 1 direct


def test_ros1_source_reads_joint_states_from_a_master(monkeypatch):
    """A stand-in master, publisher node and TCPROS stream, written from the ROS 1 specs."""

    import socket
    import struct
    import threading
    import time
    from xmlrpc.server import SimpleXMLRPCServer

    from vision_pipeline.ros1 import tcpros as ros1_tcpros
    from vision_pipeline.calibration.joint_state_sources import Ros1JointStateSource

    topic = "/franka_right/franka_state_controller/joint_states"
    names = [f"panda_joint{k}" for k in range(1, 8)] + ["panda_finger_joint1"]
    received_headers = []

    tcp = socket.socket()
    tcp.bind(("127.0.0.1", 0))
    tcp.listen(1)
    node = SimpleXMLRPCServer(("127.0.0.1", 0), logRequests=False, allow_none=True)
    node.register_function(
        lambda caller, t, protocols: [1, "", ["TCPROS", "localhost", tcp.getsockname()[1]]],
        "requestTopic",
    )
    master = SimpleXMLRPCServer(("127.0.0.1", 0), logRequests=False, allow_none=True)
    node_uri = f"http://127.0.0.1:{node.server_address[1]}/"
    master.register_function(
        lambda caller: [1, "", [[[topic, ["/franka_control"]]], [], []]], "getSystemState"
    )
    master.register_function(lambda caller, name: [1, "", node_uri], "lookupNode")

    def publish():
        connection, _ = tcp.accept()
        (length,) = struct.unpack("<I", connection.recv(4))
        received_headers.append(ros1_tcpros.decode_header(connection.recv(length)))
        connection.sendall(
            ros1_tcpros.encode_header(
                {"md5sum": ros1_tcpros.JOINT_STATE_MD5, "type": "sensor_msgs/JointState"}
            )
        )
        for seq in range(200):
            body = ros1_tcpros.encode_joint_state(
                names, [0.1 * k for k in range(8)], [0.0] * 8, seq=seq, stamp=100.5
            )
            try:
                connection.sendall(struct.pack("<I", len(body)) + body)
            except OSError:
                break
            time.sleep(0.01)
        connection.close()

    for target in (node.serve_forever, master.serve_forever, publish):
        threading.Thread(target=target, daemon=True).start()
    source = Ros1JointStateSource(
        {"master_uri": f"http://127.0.0.1:{master.server_address[1]}"},
        {"right": {"topic": topic, "joints": tuple(names[6::-1]), "master_uri": None}},
    )
    try:
        reading = None
        for _ in range(200):
            reading, why = source.read("right")
            if reading is not None:
                break
            time.sleep(0.01)
        assert reading is not None, why
        np.testing.assert_allclose(reading.q, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
        np.testing.assert_allclose(reading.dq, 0.0)
        assert received_headers[0]["topic"] == topic
        assert received_headers[0]["md5sum"] == ros1_tcpros.JOINT_STATE_MD5
    finally:
        source.close()
        node.shutdown()
        master.shutdown()
        tcp.close()


def test_ros1_source_explains_a_missing_master():
    from vision_pipeline.calibration.joint_state_sources import Ros1JointStateSource

    with socket_closed_port() as port:
        source = Ros1JointStateSource(
            {"master_uri": f"http://127.0.0.1:{port}"},
            {"right": {"topic": "/x/joint_states", "joints": ("a",), "master_uri": None}},
        )
    try:
        import time

        for _ in range(100):
            _, why = source.read("right")
            if "no ROS master" in why:
                break
            time.sleep(0.02)
        assert "no ROS master" in why and "roscore" in why
    finally:
        source.close()


def socket_closed_port():
    import contextlib
    import socket

    @contextlib.contextmanager
    def closed():
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        yield port

    return closed()
