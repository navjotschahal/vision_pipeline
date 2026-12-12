"""Camera-to-robot calibration by depth-to-model registration, for any rig in a config file.

Everything robot- and setup-specific is configuration:

- ``configs/robots/<robot>.yaml``: what an arm is (model, joints, flange);
- ``configs/calibration/registration/<rig>.yaml``: camera, arms and where they stand, the
  localisation plate, and how joint state arrives (UDP bridge from a ROS 1 PC, or CPF's
  shared memory on this PC).

Commands (``--rig`` takes a rig name or a path):

    python -m vision_pipeline.apps.robot_model_calibration rig --rig franka_bimanual
    python -m vision_pipeline.apps.robot_model_calibration state --rig franka_bimanual
    python -m vision_pipeline.apps.robot_model_calibration capture --rig franka_bimanual
    python -m vision_pipeline.apps.robot_model_calibration solve --session <dir>
    python -m vision_pipeline.apps.robot_model_calibration residuals --session <dir>

``rig`` checks a configuration and prints it; ``state`` checks the joint stream and the
forward kinematics; ``capture`` records still views and solves; ``solve`` and
``residuals`` work offline on a saved session. No starting pose is needed: the plate on
the table (or the table itself, fitted to the depth) levels the scene, a correlation
search over heading and position finds candidate poses, and robust point-to-plane ICP of
the depth against the posed model meshes refines them; the candidate that explains the
depth best wins. Nothing here commands motion.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import socket
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from vision_pipeline.apps.object_selection_config import load_object_selection_config
from vision_pipeline.apps.openarm_hand_eye import (
    PatternDetector,
    Stillness,
    draw_panel,
    pattern_from_record,
)
from vision_pipeline.apps.openarm_model_calibration import (
    CapturedView,
    RegistrationSession,
    apply_depth_options,
    depth_to_points,
    load_registration_session,
    median_depth,
)
from vision_pipeline.calibration.cloud_registration import (
    RegistrationError,
    RegistrationResult,
    RegistrationView,
    evaluate_view,
    register_views,
)
from vision_pipeline.calibration.coarse_registration import (
    PoseHypothesis,
    TablePlane,
    depth_consistency,
    rescore,
    search_level_pose,
    table_plane_from_depth,
    table_plane_from_points,
)
from vision_pipeline.calibration.hand_eye import (
    Matrix,
    board_view_angle_deg,
    invert_transform,
    rotation_angle_deg,
)
from vision_pipeline.calibration.joint_state_sources import TRANSPORTS, ArmReading
from vision_pipeline.calibration.joint_state_udp import send_joint_state
from vision_pipeline.calibration.model_cloud import MultiArmSurfaceModel
from vision_pipeline.calibration.openarm_cpf import (
    camera_orientation_summary,
    load_extrinsic_file,
    transform_difference,
)
from vision_pipeline.calibration.registration_rig import (
    RegistrationRig,
    base_from_camera,
    known_rigs,
    load_registration_rig,
    matrix_to_xyz_quat,
)
from vision_pipeline.sources.realsense import RealSenseError, RealSenseSource

RESULT_SCHEMA = "robot-model-registration-v1"
SESSION_SCHEMA = "robot-model-registration-session-v1"
# Sessions captured by the older openarm_model_calibration app; solve reads them too.
LEGACY_SESSION_SCHEMA = "openarm-model-registration-session-v1"
WINDOW = "robot model calibration"
_GREEN = (60, 220, 60)
_YELLOW = (0, 220, 255)
_RED = (60, 60, 255)
_WHITE = (235, 235, 235)
_ARM_COLOURS = ((255, 200, 0), (255, 0, 255), (0, 255, 255), (0, 165, 255))


# ---------------------------------------------------------------------------------------
# Configuration and joint state


def run_rig(args: argparse.Namespace) -> int:
    """Validate a rig and its robot files, load the models, and print the resolved setup."""

    rig = load_registration_rig(args.rig)
    print(f"rig {rig.name}: {rig.description}\n  file {rig.path}")
    print(f"  reference frame {rig.reference_frame}; results in {rig.calibration_dir}")
    print(
        f"  camera {rig.camera_serial} -> frame {rig.camera_frame}, streams from "
        f"{rig.camera_config.name}"
    )
    plate = rig.plate
    print(
        f"  plate {plate['markers_x']} x {plate['markers_y']} {plate['dictionary']}, "
        f"{plate['marker_length_metres'] * 1e3:.1f} mm tags, ids {plate.get('ids')}, height "
        + ("unknown" if rig.plate_height_m is None else f"{rig.plate_height_m * 1e3:.1f} mm")
    )
    spec = TRANSPORTS[rig.joint_state.transport]
    print(f"  joint state: {spec.name} ({spec.summary}) {dict(rig.joint_state.options)}")
    model = rig.surface_model()
    for name, arm in rig.arms.items():
        robot = arm.robot
        xyz = np.round(arm.reference_from_base[:3, 3], 4).tolist()
        print(f"  arm {name}: {robot.name} ({robot.description})")
        print(f"      robot file {robot.path}")
        print(f"      model {robot.model_xml}")
        print(f"      joints {list(robot.joints)} -> flange {robot.flange_body}")
        print(f"      base {arm.base_frame} at {xyz} in {rig.reference_frame}")
        state = {k: v for k, v in arm.state.items() if k != "joint_count"}
        print(f"      state {state}")
        for group in (f"{name}_base", name):
            count = len(model.groups[group])
            print(f"      {group}: {count} visual mesh(es)")
    print("OK")
    return 0


def run_state(args: argparse.Namespace) -> int:
    rig = load_registration_rig(args.rig)
    arms = args.arms or list(rig.arms)
    model = rig.surface_model(arms)
    source = rig.open_joint_state(arms)
    print(f"joint state for {arms} via {rig.joint_state.transport}; {source.setup_hint()}")
    try:
        deadline = time.monotonic() + args.seconds
        counts_before: dict[str, int] = {}
        last = time.monotonic()
        ok = False
        while time.monotonic() < deadline:
            time.sleep(1.0)
            source.poll()
            now = time.monotonic()
            print(f"--- t = {args.seconds - (deadline - now):.0f} s")
            all_ok = True
            for name in arms:
                reading, why = source.read(name)
                if reading is None:
                    all_ok = False
                    print(f"  {name}: {why}")
                    continue
                rate = (reading.count - counts_before.get(name, reading.count)) / max(
                    now - last, 1e-3
                )
                counts_before[name] = reading.count
                flange = model.flange_pose(name, reading.q)[:3, 3]
                print(
                    f"  {name}: {rate:.0f} Hz ({reading.source}), age {reading.age_ms:.0f} ms, "
                    f"q = {np.round(reading.q, 3).tolist()}, max |dq| "
                    f"{float(np.max(np.abs(reading.dq))):.3f} rad/s"
                )
                print(
                    f"         flange ({rig.arm(name).flange_body}) in {rig.reference_frame}: "
                    f"{np.round(flange, 3).tolist()} m"
                )
            ok = ok or all_ok
            last = now
    finally:
        source.close()
    return 0 if ok else 1


def run_fake_state(args: argparse.Namespace) -> int:
    """Send fixed joint angles over UDP, to try a udp rig with no robot (never the real arm)."""

    rig = load_registration_rig(args.rig)
    if rig.joint_state.transport != "udp":
        raise ValueError(
            f"fake-state only feeds udp rigs; {rig.name} uses {rig.joint_state.transport}"
        )
    arm = rig.arm(args.arm)
    names = list(arm.state["joints"])
    q = list(args.q) if args.q else [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785][: len(names)]
    if len(q) != len(names):
        raise ValueError(f"{arm.name} has {len(names)} joints, got {len(q)} angles")
    address = (args.host, int(rig.joint_state.options["udp_port"]))
    print(f"sending {arm.name} = {q} to {address[0]}:{address[1]} at {args.rate:.0f} Hz")
    deadline = time.monotonic() + args.seconds if args.seconds > 0 else float("inf")
    seq = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            while time.monotonic() < deadline:
                seq += 1
                send_joint_state(address, arm.name, names, q, [0.0] * len(q), seq=seq, sock=sock)
                time.sleep(1.0 / args.rate)
        except KeyboardInterrupt:
            pass
    return 0


# ---------------------------------------------------------------------------------------
# Capture


def _views_differ(
    current: dict[str, Matrix],
    captured: list[dict[str, Matrix]],
    min_move_m: float,
    min_rotation_deg: float,
) -> bool:
    """A view is new unless some earlier view had every arm's flange in nearly the same pose."""

    for previous in captured:
        same = True
        for arm, pose in current.items():
            old = previous.get(arm)
            if old is None:
                same = False
                break
            moved = float(np.linalg.norm(pose[:3, 3] - old[:3, 3]))
            turned = rotation_angle_deg(old[:3, :3].T @ pose[:3, :3])
            if moved >= min_move_m or turned >= min_rotation_deg:
                same = False
                break
        if same:
            return False
    return True


def _project(
    points: NDArray[np.float64], camera_from_world: Matrix, camera_matrix: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    camera = points @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    camera = camera[camera[:, 2] > 0.05]
    u = np.rint(camera_matrix[0, 0] * camera[:, 0] / camera[:, 2] + camera_matrix[0, 2])
    v = np.rint(camera_matrix[1, 1] * camera[:, 1] / camera[:, 2] + camera_matrix[1, 2])
    return u.astype(np.int64), v.astype(np.int64)


def averaged_plate(
    detector: PatternDetector, corners: dict[int, list[NDArray[np.float64]]], frames: int
) -> dict[str, Any] | None:
    """One plate pose from the corners averaged over a view's frames.

    Seen nearly edge-on, each frame decodes a different subset of the tags; the union
    over the frames holds them all, and averaging steadies the plate's tilt. A corner
    must be seen in a quarter of the frames to count.
    """

    minimum = max(2, frames // 4)
    ids = np.asarray(sorted(k for k, seen in corners.items() if len(seen) >= minimum), np.int32)
    if ids.size < detector.min_corners:
        return None
    mean = np.stack([np.mean(np.stack(corners[int(k)]), axis=0) for k in ids])
    observation = detector.observation_from_points(ids, mean)
    if observation is None:
        return None
    return {
        "ids": ids.tolist(),
        "corners_px": mean.tolist(),
        "camera_from_target": observation.camera_from_target.tolist(),
        "pnp_rms_px": observation.reprojection_rms_pixels,
        "view_angle_deg": board_view_angle_deg(observation.camera_from_target),
        "frames": frames,
    }


def run_capture(args: argparse.Namespace) -> int:
    rig = load_registration_rig(args.rig)
    arms = args.arms or list(rig.arms)
    for name in arms:
        rig.arm(name)
    config = load_object_selection_config(rig.camera_config)
    serial = config.realsense.serial_number
    if serial is not None and str(serial) != rig.camera_serial:
        raise ValueError(
            f"{rig.camera_config} is for camera {serial}, the rig for {rig.camera_serial}"
        )
    options: dict[str, Any] = {}
    if args.depth_preset is not None or args.laser_power is not None:
        options = apply_depth_options(rig.camera_serial, args.depth_preset, args.laser_power)
        print(f"depth options: {options}")
    pattern = pattern_from_record(rig.plate)
    print(f"plate: {pattern.describe()}")
    model = rig.surface_model(arms)
    overlay_model = MultiArmSurfaceModel(
        [rig.arm(name).model_spec() for name in arms], density_per_m2=8_000.0, min_points_per_geom=5
    )
    overlay_calibration: Matrix | None = None
    if rig.current_calibration.is_file() and not args.no_overlay:
        overlay_calibration = invert_transform(
            load_extrinsic_file(rig.current_calibration).world_from_camera
        )
        print(f"overlay: model drawn with {rig.current_calibration}")
    states = rig.open_joint_state(arms)
    print(f"joint state via {rig.joint_state.transport}: {states.setup_hint()}")
    # 1280x720 colour keeps the plate's tags as large as possible; 848x480 is the D435's
    # best depth mode. Depth is aligned to colour, so both share these intrinsics, and
    # the colour optical frame is the same physical frame at any resolution.
    stream = dataclasses.replace(
        config.realsense,
        color_width=args.color[0],
        color_height=args.color[1],
        color_fps=args.fps,
        depth_width=args.depth[0],
        depth_height=args.depth[1],
        depth_fps=args.fps,
    )
    source = RealSenseSource(stream)
    try:
        source.open()
    except RealSenseError as error:
        states.close()
        print(f"RealSense error: {error}", file=sys.stderr)
        return 2
    info = source.info
    if info.serial_number != rig.camera_serial:
        source.close()
        states.close()
        raise ValueError(f"opened camera {info.serial_number}, the rig is for {rig.camera_serial}")
    first = source.read()
    k = first.color_intrinsics
    camera_matrix = np.array([[k.fx, 0.0, k.cx], [0.0, k.fy, k.cy], [0.0, 0.0, 1.0]])
    detector = PatternDetector(pattern, camera_matrix, 8)
    header = {
        "schema": SESSION_SCHEMA,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rig": str(rig.path),
        "rig_name": rig.name,
        "arms": arms,
        "world_frame": rig.reference_frame,
        "camera_frame": rig.camera_frame,
        "joint_state": {
            "transport": rig.joint_state.transport,
            **{key: str(value) for key, value in rig.joint_state.options.items()},
        },
        "arm_models": {
            name: {
                "robot": rig.arm(name).robot.name,
                "robot_file": str(rig.arm(name).robot.path),
                "model_xml": str(rig.arm(name).model_xml),
                "reference_from_base": rig.arm(name).reference_from_base.tolist(),
                "model_joints": list(rig.arm(name).model_joints),
                "state": {
                    key: list(value) if isinstance(value, tuple) else value
                    for key, value in rig.arm(name).state.items()
                },
            }
            for name in arms
        },
        "camera": {
            "serial": info.serial_number,
            "name": info.device_name,
            "firmware": info.firmware_version,
            "usb_type_descriptor": info.usb_type_descriptor,
            "width": k.width,
            "height": k.height,
            "camera_matrix": camera_matrix.tolist(),
            "depth_scale_metres": info.depth_scale_metres,
            "depth_options": options,
        },
        "board": {
            **pattern.record(),
            "height_mm": None if rig.plate_height_m is None else rig.plate_height_m * 1e3,
        },
        "capture": {
            "frames_per_view": args.frames_per_view,
            "settle_s": args.settle_s,
            "dq_still_rad_s": args.dq_still,
            "min_flange_move_m": args.min_move,
            "min_rotation_deg": args.min_rotation_deg,
        },
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session = RegistrationSession(rig.sessions_dir / f"{stamp}_{'_'.join(arms)}", header)
    print(f"session {session.directory}")
    stillness = {name: Stillness(args.dq_still, args.settle_s) for name in arms}
    captured: list[dict[str, Matrix]] = []
    frames: list[NDArray[np.float32]] = []
    plate_corners: dict[int, list[NDArray[np.float64]]] = {}
    collecting = False
    force = False
    last_print = 0.0
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            frame = source.read()
            now = time.monotonic()
            states.poll()
            image = frame.color.payload.data.copy()
            depth = frame.depth.payload.data
            readings: dict[str, ArmReading] = {}
            reasons: list[str] = []
            ready = True
            for name in arms:
                reading, why = states.read(name)
                if reading is None:
                    reasons.append(why)
                    ready = False
                    continue
                readings[name] = reading
                still, held = stillness[name].update(reading.dq, now)
                if not still:
                    reasons.append(f"{name}: {'moving' if held == 0 else f'settling {held:.1f} s'}")
                    ready = False
            detection, why = detector.detect(image, lambda p: p)
            if detection is None:
                reasons.append(f"plate: {why}")
            flanges = {name: model.flange_pose(name, r.q) for name, r in readings.items()}
            novel = True
            if ready:
                novel = _views_differ(flanges, captured, args.min_move, args.min_rotation_deg)
                # Space captures a small move; an unchanged pose would only add a duplicate.
                if force and not collecting and not _views_differ(flanges, captured, 0.005, 2.0):
                    print("space ignored: this pose is already captured; move the arm first")
                    force = False
                if not novel:
                    reasons.append("no arm has moved enough since a captured view")
            if ready and (novel or force):
                collecting = True
            if collecting and not ready:
                frames, collecting, force = [], False, False
                plate_corners = {}
            if collecting:
                frames.append(depth.copy())
                if detection is not None:
                    for corner_id, corner in zip(
                        detection.ids.tolist(), detection.corners_undistorted, strict=True
                    ):
                        plate_corners.setdefault(int(corner_id), []).append(corner)
                if len(frames) >= args.frames_per_view:
                    median = median_depth(frames, max(3, args.frames_per_view // 2))
                    view = CapturedView(
                        name=session.next_name(),
                        depth=median,
                        color=frame.color.payload.data.copy(),
                        joints={
                            name: dict(zip(rig.arm(name).model_joints, r.q.tolist(), strict=True))
                            for name, r in readings.items()
                        },
                        hands={name: pose[:3, 3].tolist() for name, pose in flanges.items()},
                        board=averaged_plate(detector, plate_corners, len(frames)),
                        frames_averaged=len(frames),
                        depth_valid_fraction=float(np.mean(median > 0)),
                    )
                    session.add(view)
                    captured.append(flanges)
                    print(
                        f"captured {view.name}: depth valid {view.depth_valid_fraction:.0%}, "
                        f"plate {'yes' if view.board else 'no'}, arms {list(view.joints)}",
                        flush=True,
                    )
                    print("\a", end="", flush=True)
                    frames, collecting, force = [], False, False
                    plate_corners = {}
            # overlay
            invalid = depth <= 0
            image[invalid] = (0.6 * image[invalid]).astype(np.uint8)
            if overlay_calibration is not None and readings:
                for index, (name, reading) in enumerate(readings.items()):
                    surface = overlay_model.surface({name: reading.q}, (f"{name}_base", name))
                    u, v = _project(surface.points, overlay_calibration, camera_matrix)
                    inside = (u >= 0) & (u < image.shape[1]) & (v >= 0) & (v < image.shape[0])
                    image[v[inside], u[inside]] = _ARM_COLOURS[index % len(_ARM_COLOURS)]
            if detection is not None:
                for u_, v_ in np.rint(detection.corners_px).astype(np.int32):
                    cv2.circle(image, (int(u_), int(v_)), 3, _GREEN, -1, cv2.LINE_AA)
            status = (
                f"CAPTURING {len(frames)}/{args.frames_per_view}"
                if collecting
                else ("READY - hold still" if ready and novel else "WAITING")
            )
            lines = [(f"views {session.count}   {status}", _GREEN if collecting else _YELLOW)]
            for reason in reasons[:4]:
                lines.append((reason[:110], _RED if "joint state" in reason else _WHITE))
            if detection is not None:
                lines.append(
                    (
                        f"plate: {detection.ids.size} corners, "
                        f"PnP {detection.observation.reprojection_rms_pixels:.2f} px, "
                        f"{detection.distance_m:.2f} m",
                        _WHITE,
                    )
                )
            lines.append(
                (
                    f"depth valid {float(np.mean(~invalid)):.0%} (dark = no depth)   "
                    "space: capture a small move   q: finish",
                    (180, 180, 180),
                )
            )
            draw_panel(image, lines)
            cv2.imshow(WINDOW, image)
            if now - last_print >= 5.0:
                last_print = now
                print(f"{status} views={session.count} " + "; ".join(reasons[:3]), flush=True)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                force = True
    except KeyboardInterrupt:
        print("\ninterrupted by operator")
    finally:
        source.close()
        states.close()
        cv2.destroyAllWindows()
    print(f"{session.count} views saved in {session.directory}")
    if session.count == 0:
        return 1
    if not args.no_solve:
        return 0 if solve_session(session.directory, args) is not None else 1
    return 0


# ---------------------------------------------------------------------------------------
# Solve


@dataclass(frozen=True, slots=True)
class SessionData:
    rig: RegistrationRig
    header: dict[str, Any]
    records: list[dict[str, Any]]
    arms: list[str]
    model: MultiArmSurfaceModel
    camera_matrix: NDArray[np.float64]
    plate_height_m: float | None
    # Table plane per view (camera frame), from the plate or fitted to the depth.
    tables: dict[str, tuple[TablePlane, str]] = dataclasses.field(default_factory=dict)


def _joints_of(data: SessionData, record: dict[str, Any]) -> dict[str, NDArray[np.float64]]:
    joints: dict[str, NDArray[np.float64]] = {}
    for name in data.arms:
        values = record.get("joints", {}).get(name)
        if values is not None:
            order = data.rig.arm(name).model_joints
            joints[name] = np.asarray([values[joint] for joint in order], dtype=np.float64)
    return joints


def _surface(
    data: SessionData, record: dict[str, Any], arms: list[str] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    chosen = data.arms if arms is None else arms
    joints = _joints_of(data, record)
    groups = [f"{name}_base" for name in chosen] + [name for name in chosen if name in joints]
    surface = data.model.surface(joints, groups)
    return surface.points, surface.normals


def _plate_points(data: SessionData, record: dict[str, Any]) -> NDArray[np.float64] | None:
    board = record.get("board")
    if not board:
        return None
    pattern = pattern_from_record(data.header["board"])
    camera_from_target = np.asarray(board["camera_from_target"], dtype=np.float64)
    corners = pattern.object_points[np.asarray(board["ids"], dtype=np.int64)]
    return np.asarray(corners @ camera_from_target[:3, :3].T + camera_from_target[:3, 3])


def _table_plane(data: SessionData, record: dict[str, Any]) -> tuple[TablePlane, str]:
    """The table under this view: from the plate's corners, else fitted to the depth."""

    name = str(record["name"])
    if name not in data.tables:
        plate = _plate_points(data, record)
        height = data.plate_height_m or 0.0
        if plate is not None:
            data.tables[name] = (table_plane_from_points(plate, height), "plate")
        else:
            points, _ = depth_to_points(
                record["depth"], data.camera_matrix, stride=4, min_depth=0.25, max_depth=4.0
            )
            plane, _ = table_plane_from_depth(points, height_world=height)
            data.tables[name] = (plane, "depth")
    return data.tables[name]


def build_views(
    data: SessionData,
    world_from_camera: Matrix,
    args: argparse.Namespace,
    arms: list[str] | None = None,
) -> list[RegistrationView]:
    views = []
    for record in data.records:
        points, _ = depth_to_points(
            record["depth"],
            data.camera_matrix,
            stride=args.stride,
            min_depth=0.25,
            max_depth=args.max_depth,
        )
        model_points, model_normals = _surface(data, record, arms)
        world = points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
        low = model_points.min(axis=0) - args.margin
        high = model_points.max(axis=0) + args.margin
        # The plate localises (it seeds the search); ICP fits robot geometry alone unless
        # --plate-in-icp also constrains the tilt with it.
        plate = _plate_points(data, record) if args.plate_in_icp else None
        # Drop the table top: its points sit next to the base's bottom face.
        table, _ = _table_plane(data, record)
        table_z = float(world_from_camera[2, :3] @ table.point_camera + world_from_camera[2, 3])
        low[2] = max(low[2], table_z + args.table_clearance)
        keep = np.all((world >= low) & (world <= high), axis=1)
        views.append(
            RegistrationView(
                str(record["name"]),
                points[keep],
                model_points,
                model_normals,
                plate,
                data.plate_height_m if plate is not None else 0.0,
            )
        )
    return views


def _register(
    data: SessionData,
    start: Matrix,
    args: argparse.Namespace,
    schedule: list[tuple[float, float]],
    arms: list[str] | None = None,
) -> RegistrationResult:
    x = start
    result: RegistrationResult | None = None
    for max_distance, final_distance in schedule:
        views = build_views(data, x, args, arms)
        result = register_views(
            views,
            x,
            max_distance_m=max_distance,
            final_distance_m=final_distance,
            iterations=args.iterations,
            prior_translation_m=args.prior_mm / 1000.0 if args.prior_mm > 0 else None,
            prior_rotation_deg=args.prior_deg if args.prior_deg > 0 else None,
        )
        x = result.world_from_camera
    assert result is not None
    return result


def _depth_score(data: SessionData, world_from_camera: Matrix) -> tuple[int, int, int]:
    totals = np.zeros(3, dtype=np.int64)
    for record in data.records:
        points, normals = _surface(data, record)
        totals += np.asarray(
            depth_consistency(
                record["depth"], data.camera_matrix, world_from_camera, points, normals
            )
        )
    return int(totals[0]), int(totals[1]), int(totals[2])


def _pose_groups(data: SessionData, tolerance_rad: float = 1e-3) -> list[list[int]]:
    """Views grouped by arm pose: views whose joints all agree within the tolerance."""

    groups: list[tuple[dict[str, NDArray[np.float64]], list[int]]] = []
    for index, record in enumerate(data.records):
        joints = _joints_of(data, record)
        for reference, members in groups:
            if reference.keys() == joints.keys() and all(
                float(np.max(np.abs(reference[a] - joints[a]))) < tolerance_rad for a in joints
            ):
                members.append(index)
                break
        else:
            groups.append((joints, [index]))
    return [members for _, members in groups]


def _search(data: SessionData, args: argparse.Namespace) -> tuple[list[PoseHypothesis], str]:
    record = max(
        data.records,
        key=lambda r: (len(_joints_of(data, r)), len((r.get("board") or {}).get("ids", []))),
    )
    plane, plane_source = _table_plane(data, record)
    points, _ = depth_to_points(
        record["depth"], data.camera_matrix, stride=4, min_depth=0.25, max_depth=args.max_depth
    )
    model_points, model_normals = _surface(data, record)
    started = time.monotonic()
    hypotheses = search_level_pose(
        points,
        plane,
        model_points,
        heading_step_deg=args.heading_step,
        z_range_m=(args.table_clearance, 1.4),
        max_range_m=args.max_depth,
    )
    hypotheses = rescore(
        hypotheses, record["depth"], data.camera_matrix, model_points, model_normals
    )
    print(
        f"search on {record['name']}: table level from the {plane_source} "
        f"(plane RMS {plane.rms_m * 1e3:.1f} mm), "
        f"{len(hypotheses)} candidates in {time.monotonic() - started:.1f} s"
    )
    for hypothesis in hypotheses[:5]:
        print(
            f"  heading {hypothesis.heading_deg:6.1f} deg, overlap {hypothesis.overlap:6.0f}, "
            f"depth inliers {hypothesis.inliers}, violations {hypothesis.violations}"
        )
    return hypotheses, plane_source


def _load_session(session_dir: Path, args: argparse.Namespace) -> SessionData:
    header, records = load_registration_session(session_dir)
    schema = header.get("schema")
    if schema == LEGACY_SESSION_SCHEMA:
        # Captured by openarm_model_calibration: its header names a hand-eye rig file, so
        # the registration rig must be given; joint names already match the robot files.
        if not args.rig:
            raise ValueError(f"{session_dir} is an OpenArm-app session; pass --rig")
        rig = load_registration_rig(args.rig)
        # A static capture had no driver: every arm of the rig, bases only.
        arms = [str(name) for name in header["arms"]] or list(rig.arms)
    elif schema == SESSION_SCHEMA:
        rig = load_registration_rig(args.rig or header["rig"])
        arms = [str(name) for name in header["arms"]]
        for name in arms:
            recorded = np.asarray(header["arm_models"][name]["reference_from_base"])
            if not np.allclose(recorded, rig.arm(name).reference_from_base, atol=1e-9):
                print(
                    f"note: {name} base pose in {rig.path} differs from the one at capture; "
                    "using the rig file's"
                )
    else:
        raise ValueError(f"{session_dir}: unknown session schema {schema!r}")
    height = header["board"].get("height_mm")
    if args.plate_height_mm is not None:
        height = args.plate_height_mm
    return SessionData(
        rig=rig,
        header=header,
        records=records,
        arms=arms,
        model=rig.surface_model(arms),
        camera_matrix=np.asarray(header["camera"]["camera_matrix"], dtype=np.float64),
        plate_height_m=None if height is None else float(height) / 1000.0,
    )


def solve_session(session_dir: Path, args: argparse.Namespace) -> dict[str, Any] | None:
    data = _load_session(session_dir, args)
    if not data.records:
        print("no views in the session")
        return None
    rig = data.rig
    print(
        f"{len(data.records)} view(s), arms {data.arms}, plate height "
        + (
            "free (tilt only)"
            if data.plate_height_m is None
            else f"{data.plate_height_m * 1e3:.1f} mm"
        )
    )
    init_choice = args.init
    if init_choice == "auto":
        init_choice = "current" if rig.current_calibration.is_file() else "search"
    fine = [(args.max_distance, args.final_distance), (args.max_distance / 2, args.final_distance)]
    if init_choice == "search":
        hypotheses, plane_source = _search(data, args)
        starts = [h.world_from_camera for h in hypotheses[: args.candidates]]
        schedule = [(0.10, 0.03), (0.05, args.final_distance), *fine[1:]]
        init_source = f"search (table level from the {plane_source})"
    else:
        path = rig.current_calibration if init_choice == "current" else Path(init_choice)
        starts = [load_extrinsic_file(path).world_from_camera]
        schedule = fine
        init_source = str(path)
    print(f"initial estimate: {init_source}")
    best: tuple[tuple[int, int, int], RegistrationResult, Matrix] | None = None
    tried: list[dict[str, Any]] = []
    for index, start in enumerate(starts):
        try:
            result = _register(data, start, args, schedule)
        except RegistrationError as error:
            print(f"  candidate {index + 1}: registration failed: {error}")
            continue
        score = _depth_score(data, result.world_from_camera)
        mm, deg = transform_difference(result.world_from_camera, start)
        print(
            f"  candidate {index + 1}: RMS {result.rms_mm:.1f} mm, {result.inliers} inliers, "
            f"depth inliers {score[0]}, violations {score[1]}, moved {mm:.0f} mm / {deg:.1f} deg"
        )
        tried.append(
            {
                "fitted_points": result.inliers,
                "rms_mm": result.rms_mm,
                "world_from_camera": result.world_from_camera.tolist(),
            }
        )
        # The winner is the candidate that fits the most depth points within the final ICP
        # distance. (Agreement with the depth image is reported, not used to pick: its
        # tolerance grows with distance, so it favours poses that put the robot too far.)
        if best is None or result.inliers > best[1].inliers:
            best = (score, result, start)
    if best is None:
        print("no candidate registered")
        return None
    score, result, start = best
    x = result.world_from_camera
    ambiguity = None
    for other in tried:
        other_x = np.asarray(other["world_from_camera"])
        mm, deg = transform_difference(x, other_x)
        if (mm > 30 or deg > 3) and other["fitted_points"] > 0.85 * result.inliers:
            ambiguity = {
                "translation_mm": mm,
                "rotation_deg": deg,
                "fitted_points": other["fitted_points"],
            }
            print(
                f"WARNING: a different pose ({mm:.0f} mm, {deg:.1f} deg away) explains the depth "
                "almost as well; add views with the arms in distinct poses"
            )
            break

    stability: dict[str, Any] = {}
    poses = _pose_groups(data)
    if len(poses) < len(data.records):
        print(f"{len(data.records)} views hold {len(poses)} distinct arm poses")
    if len(poses) >= 3:
        # Leave out one POSE at a time (all its views): a repeated view of the same pose
        # would otherwise stay in and make the check look better than it is.
        worst_mm = worst_deg = 0.0
        held_rms = []
        views = build_views(data, x, args)
        for group in poses:
            subset = dataclasses.replace(
                data, records=[r for i, r in enumerate(data.records) if i not in group]
            )
            try:
                partial = _register(subset, x, args, fine[1:])
            except RegistrationError:
                continue
            mm, deg = transform_difference(x, partial.world_from_camera)
            worst_mm, worst_deg = max(worst_mm, mm), max(worst_deg, deg)
            held_rms.append(
                evaluate_view(
                    views[group[0]], partial.world_from_camera, distance_m=args.final_distance
                ).rms_mm
            )
        stability = {
            "distinct_poses": len(poses),
            "leave_one_out_max_translation_mm": worst_mm,
            "leave_one_out_max_rotation_deg": worst_deg,
            "held_out_rms_mm": held_rms,
        }
    per_arm: dict[str, Any] = {}
    moving = [n for n in data.arms if all(n in _joints_of(data, r) for r in data.records)]
    if len(moving) > 1:
        for name in moving:
            try:
                alone = _register(data, x, args, fine[1:], arms=[name])
            except RegistrationError as error:
                per_arm[name] = {"error": str(error)}
                continue
            mm, deg = transform_difference(x, alone.world_from_camera)
            per_arm[name] = {
                "translation_mm": mm,
                "rotation_deg": deg,
                "rms_mm": alone.rms_mm,
                "world_from_camera": alone.world_from_camera.tolist(),
            }
    in_bases: dict[str, Any] = {}
    for name in data.arms:
        matrix = base_from_camera(rig, name, x)
        xyz, quat = matrix_to_xyz_quat(matrix)
        arm = rig.arm(name)
        in_bases[name] = {
            "base_frame": arm.base_frame,
            "base_from_camera": matrix.tolist(),
            "xyz": xyz,
            "quaternion_xyzw": quat,
            "ros1_static_tf": "rosrun tf2_ros static_transform_publisher "
            + " ".join(f"{value:.6f}" for value in xyz + quat)
            + f" {arm.base_frame} {rig.camera_frame}",
        }
    record = {
        "schema": RESULT_SCHEMA,
        "method": (
            "depth-to-model registration: robust point-to-plane ICP of RealSense depth against "
            "the MuJoCo visual meshes of each arm posed with its joint state (UDP bridge), "
            + (
                "plate tilt as a constraint"
                if args.plate_in_icp
                else "robot geometry only (plate or table used only to localise)"
            )
        ),
        "rig": str(rig.path),
        "world_frame": rig.reference_frame,
        "camera_frame": rig.camera_frame,
        "camera_serial": data.header["camera"]["serial"],
        "arm": "+".join(data.arms),
        "arms": data.arms,
        "measured_on": datetime.now(UTC).date().isoformat(),
        "session_dir": str(session_dir),
        "color_resolution": [data.header["camera"]["width"], data.header["camera"]["height"]],
        "camera_matrix": data.header["camera"]["camera_matrix"],
        "board": data.header["board"],
        "reference_from_base": {
            name: rig.arm(name).reference_from_base.tolist() for name in data.arms
        },
        "initial_estimate": init_source,
        "world_from_camera": x.tolist(),
        "camera_from_world": invert_transform(x).tolist(),
        "camera_position_world_metres": x[:3, 3].tolist(),
        **camera_orientation_summary(x),
        "camera_in_arm_base": in_bases,
        "ros1_static_tf": "rosrun tf2_ros static_transform_publisher "
        + " ".join(f"{value:.6f}" for value in sum(matrix_to_xyz_quat(x), []))
        + f" {rig.reference_frame} {rig.camera_frame}",
        "views": [dataclasses.asdict(fit) for fit in result.views],
        "samples": len(result.views),
        "inliers": result.inliers,
        "rms_mm": result.rms_mm,
        "plane_points": result.plane_points,
        "plane_rms_mm": result.plane_rms_mm,
        "plate_height_m": result.plane_height_m,
        "observability": list(result.observability),
        "weakest_direction": result.weakest,
        "converged": result.converged,
        "depth_check": {"inliers": score[0], "violations": score[1], "visible": score[2]},
        "ambiguity": ambiguity,
        "stability": stability,
        "per_arm": per_arm,
        "comparisons": {},
    }
    mm, deg = transform_difference(x, start)
    comparisons: dict[str, Any] = {"initial_estimate": {"translation_mm": mm, "rotation_deg": deg}}
    if rig.current_calibration.is_file():
        mm, deg = transform_difference(
            x, load_extrinsic_file(rig.current_calibration).world_from_camera
        )
        comparisons["previous_current"] = {"translation_mm": mm, "rotation_deg": deg}
    record["comparisons"] = comparisons
    print_result(record)
    if args.no_save:
        print("--no-save: nothing written")
        return record
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rig.calibration_dir.mkdir(parents=True, exist_ok=True)
    path = rig.calibration_dir / f"model_registration_{stamp}.json"
    path.write_text(json.dumps(record, indent=2))
    (session_dir / "result.json").write_text(json.dumps(record, indent=2))
    print(f"saved {path}")
    if not args.no_current:
        rig.current_calibration.write_text(json.dumps(record, indent=2))
        print(f"saved {rig.current_calibration}")
    return record


def print_result(record: dict[str, Any]) -> None:
    print("\n=== depth-to-model registration ===")
    position = np.round(record["camera_position_world_metres"], 4).tolist()
    print(f"camera position in {record['world_frame']}: {position} m")
    print(
        f"heading {record['heading_deg']:.2f} deg, pitch down "
        f"{record['camera_pitch_down_deg']:.2f} deg, image roll {record['camera_roll_deg']:.2f} deg"
    )
    print(
        f"{record['inliers']} depth points within tolerance over {record['samples']} view(s), "
        f"point-to-plane RMS {record['rms_mm']:.1f} mm"
    )
    if record["plane_points"]:
        print(
            f"plate: {record['plane_points']} corners, plane RMS {record['plane_rms_mm']:.1f} mm, "
            f"plate face at z = {record['plate_height_m']:.4f} m in {record['world_frame']}"
        )
    for fit in record["views"]:
        print(
            f"  {fit['name']}: {fit['inliers']}/{fit['candidates']} points, "
            f"RMS {fit['rms_mm']:.1f} mm, median {fit['median_mm']:.1f} mm, "
            f"model coverage {fit['model_coverage']:.0%}"
        )
    check = record["depth_check"]
    print(
        f"depth check: {check['inliers']} of {check['visible']} visible model points agree, "
        f"{check['violations']} seen through"
    )
    obs = record["observability"]
    weak = "   <-- poorly constrained, add arm poses" if obs[0] < 0.01 else ""
    print(
        f"observability (weakest/strongest) {obs[0]:.4f}; "
        f"weakest direction: {record['weakest_direction']}{weak}"
    )
    if record["stability"]:
        s = record["stability"]
        print(
            f"leave-one-pose-out ({s.get('distinct_poses', '?')} poses): camera moves at most "
            f"{s['leave_one_out_max_translation_mm']:.1f} mm / "
            f"{s['leave_one_out_max_rotation_deg']:.2f} deg; "
            f"held-out RMS {np.round(s['held_out_rms_mm'], 1).tolist()} mm"
        )
    for name, entry in record["per_arm"].items():
        if "error" in entry:
            print(f"{name} alone: {entry['error']}")
        else:
            print(
                f"{name} alone: {entry['translation_mm']:.1f} mm, {entry['rotation_deg']:.2f} deg "
                f"from the joint solve (base placement + kinematics disagreement)"
            )
    print(f"{record['world_frame']}: {record['ros1_static_tf']}")
    for name, entry in record["camera_in_arm_base"].items():
        print(f"{name}: {entry['ros1_static_tf']}")
    for name, comparison in record["comparisons"].items():
        print(
            f"vs {name}: {comparison['translation_mm']:.1f} mm, "
            f"{comparison['rotation_deg']:.2f} deg"
        )


def run_solve(args: argparse.Namespace) -> int:
    return 0 if solve_session(Path(args.session), args) is not None else 1


def run_residuals(args: argparse.Namespace) -> int:
    """Colour each view's depth by distance to the posed model and save PNGs."""

    from scipy.spatial import cKDTree

    session_dir = Path(args.session)
    data = _load_session(session_dir, args)
    calibration_path = Path(args.calibration) if args.calibration else data.rig.current_calibration
    x = load_extrinsic_file(calibration_path).world_from_camera
    camera_from_world = invert_transform(x)
    k = data.camera_matrix
    for record in data.records:
        depth = record["depth"]
        height, width = depth.shape
        points, flat = depth_to_points(depth, k, stride=1, min_depth=0.25, max_depth=args.max_depth)
        world = points @ x[:3, :3].T + x[:3, 3]
        model_points, _ = _surface(data, record)
        distance, _ = cKDTree(model_points).query(world, distance_upper_bound=args.max_distance)
        loaded = cv2.imread(str(session_dir / f"{record['name']}.color.png"))
        overlay = np.zeros((height, width, 3), np.uint8) if loaded is None else loaded.copy()
        near = np.isfinite(distance)
        scaled = np.clip(distance[near] / args.max_distance * 255, 0, 255).astype(np.uint8)
        colours = cv2.applyColorMap(scaled, cv2.COLORMAP_JET).reshape(-1, 3)
        rows, cols = np.divmod(flat[near], width)
        overlay[rows, cols] = colours
        u, v = _project(model_points[::4], camera_from_world, k)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        overlay[v[inside], u[inside]] = (255, 255, 255)
        text = (
            f"{record['name']}: {int(near.sum())} depth points within "
            f"{args.max_distance * 1e3:.0f} mm of the model (blue near, red far); white = model"
        )
        cv2.putText(overlay, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _WHITE, 1, cv2.LINE_AA)
        out = session_dir / f"{record['name']}.residual.png"
        cv2.imwrite(str(out), overlay)
        print(f"{record['name']}: wrote {out}")
    return 0


# ---------------------------------------------------------------------------------------
# CLI


def _add_solve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--init",
        default="auto",
        help="auto (current calibration if any, else search) | search | current | path",
    )
    parser.add_argument("--candidates", type=int, default=6, help="search: hypotheses refined")
    parser.add_argument("--heading-step", type=float, default=3.0, help="search: degrees")
    parser.add_argument("--stride", type=int, default=2, help="depth pixel stride")
    parser.add_argument("--max-depth", type=float, default=4.0, help="ignore depth beyond, m")
    parser.add_argument(
        "--margin", type=float, default=0.15, help="crop: m around the posed model's box"
    )
    parser.add_argument(
        "--table-clearance", type=float, default=0.02, help="crop: m above the plate plane"
    )
    parser.add_argument("--max-distance", type=float, default=0.04)
    parser.add_argument("--final-distance", type=float, default=0.01)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument(
        "--plate-in-icp",
        action="store_true",
        help="also constrain ICP with the plate's tilt (default: the plate only seeds the search)",
    )
    parser.add_argument(
        "--plate-height-mm",
        type=float,
        default=None,
        help="plate face above the arm base's z = 0; default: the rig's (null = free)",
    )
    parser.add_argument(
        "--prior-mm", type=float, default=0.0, help="prior sigma on camera position; 0 disables"
    )
    parser.add_argument(
        "--prior-deg", type=float, default=0.0, help="prior sigma on camera rotation; 0 disables"
    )
    parser.add_argument("--no-current", action="store_true", help="do not overwrite current.json")
    parser.add_argument(
        "--no-save", action="store_true", help="print the result only; write no file at all"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--rig",
        default=None,
        help=f"rig name in configs/calibration/registration/ ({', '.join(known_rigs())}) or "
        "a path; solve and residuals default to the session's",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    rig = commands.add_parser("rig", help="validate a rig and its robot files, print the setup")
    rig.set_defaults(run=run_rig)

    state = commands.add_parser("state", help="check the joint-state bridge and FK")
    state.add_argument("--arms", nargs="+")
    state.add_argument("--seconds", type=float, default=6.0)
    state.set_defaults(run=run_state)

    fake = commands.add_parser("fake-state", help="send fixed joint angles (no robot needed)")
    fake.add_argument("--arm", required=True)
    fake.add_argument("--q", type=float, nargs="+", help="joint angles, rad (default: ready)")
    fake.add_argument("--host", default="127.0.0.1")
    fake.add_argument("--rate", type=float, default=30.0)
    fake.add_argument("--seconds", type=float, default=0.0, help="0: until Ctrl-C")
    fake.set_defaults(run=run_fake_state)

    capture = commands.add_parser("capture", help="record depth + joint state views, then solve")
    capture.add_argument("--arms", nargs="+", help="default: every arm in the rig")
    capture.add_argument("--depth-preset", default=None, choices=(
        "custom", "default", "hand", "high_accuracy", "high_density"
    ))  # fmt: skip
    capture.add_argument("--laser-power", type=float, default=None)
    capture.add_argument(
        "--color", type=int, nargs=2, default=[1280, 720], metavar=("W", "H"), help="colour"
    )
    capture.add_argument(
        "--depth", type=int, nargs=2, default=[848, 480], metavar=("W", "H"), help="depth"
    )
    capture.add_argument("--fps", type=int, default=30)
    capture.add_argument("--frames-per-view", type=int, default=15)
    capture.add_argument("--settle-s", type=float, default=0.8)
    capture.add_argument("--dq-still", type=float, default=0.02, help="rad/s")
    capture.add_argument("--min-move", type=float, default=0.08, help="m of flange travel")
    capture.add_argument("--min-rotation-deg", type=float, default=15.0)
    capture.add_argument("--no-overlay", action="store_true")
    capture.add_argument("--no-solve", action="store_true")
    _add_solve_arguments(capture)
    capture.set_defaults(run=run_capture)

    solve = commands.add_parser("solve", help="register a recorded session")
    solve.add_argument("--session", required=True)
    _add_solve_arguments(solve)
    solve.set_defaults(run=run_solve)

    residuals = commands.add_parser("residuals", help="per-view depth-to-model distance images")
    residuals.add_argument("--session", required=True)
    residuals.add_argument("--calibration", default=None, help="default: the rig's current.json")
    residuals.add_argument("--max-distance", type=float, default=0.03)
    residuals.add_argument("--max-depth", type=float, default=4.0)
    residuals.add_argument("--plate-height-mm", type=float, default=None)
    residuals.set_defaults(run=run_residuals)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rig is None and args.command not in ("solve", "residuals"):
        parser.error(f"--rig is required for {args.command}; known rigs: {', '.join(known_rigs())}")
    try:
        return int(args.run(args))
    except (RuntimeError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
