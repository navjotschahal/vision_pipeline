"""Click an object, track it, and publish where it is in the robot's base frame over ROS 1.

    python -m vision_pipeline.apps.object_target_publisher --rig franka_right_arm_fr3

The vision side of a reach/follow/touch demo, and nothing more: it knows no controller.
The selection pipeline (click -> EfficientTAM mask and tracking -> metric geometry, as in
``select_object``) gives the object's filtered surface points in the camera frame; the
rig's camera calibration (``<calibration_dir>/current.json``) puts them in the rig's
reference frame, whose +z must be up. Two ``geometry_msgs/PoseStamped`` topics, each the
median of the last ``--window`` frames, orientation identity, at the mask rate:

``--topic`` (default ``/vision_pipeline/target``)
    With ``--point top`` (default), the centre of the object's top surface: height is the
    95th percentile of the points' z, x/y the mean of the points within 1 cm of it. This
    is where a touch lands. ``--point centroid`` gives the mean of the visible surface
    instead, which sits toward the camera by up to half the object's depth.
``--support-topic`` (default ``/vision_pipeline/support``)
    The point on the table directly below the target, from the support plane fitted
    around the object. Only while that plane is found and roughly horizontal; a robot can
    use its z as the floor it must not go below.

Nothing is published while nothing is tracked, so a consumer sees the target go stale.

Any robot-side node consumes it; for the Franka that is CPF's
``src/ros1/scripts/attractor_follow.py`` on the NUC. ROS 1 is spoken directly (no ROS
install here); the ROS master is the rig's ``joint_state.master_uri``. Subscribers on the
robot PC connect back to this PC, on ``--xmlrpc-port`` and ``--tcpros-port``.

Keys: left click selects, c clears, q quits.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

from vision_pipeline.apps.object_selection_config import (
    build_segmenter,
    load_object_selection_config,
)
from vision_pipeline.apps.select_object import SelectionView, run_view_loop
from vision_pipeline.calibration.hand_eye import invert_transform
from vision_pipeline.calibration.openarm_cpf import load_extrinsic_file
from vision_pipeline.calibration.registration_rig import load_registration_rig
from vision_pipeline.geometry.camera import PinholeIntrinsics
from vision_pipeline.perception.objects.selected_geometry import SelectedGeometryEstimator
from vision_pipeline.perception.objects.selection import SelectionSession
from vision_pipeline.perception.objects.tabletop import SupportPlane
from vision_pipeline.ros1.messages import (
    POSE_STAMPED,
    POSE_STAMPED_DEFINITION,
    POSE_STAMPED_MD5,
    encode_pose_stamped,
)
from vision_pipeline.ros1.node import Publication, Ros1Node
from vision_pipeline.runtime.latest_rgbd import LatestRgbdCapture
from vision_pipeline.runtime.selection_pipeline import GeometryOutput, MaskOutput, SelectionPipeline
from vision_pipeline.sources.realsense import RealSenseError, RealSenseSource

_GREEN = (60, 220, 60)
_YELLOW = (0, 220, 255)
_WHITE = (235, 235, 235)

TOP_PERCENTILE = 95.0
TOP_BAND_METRES = 0.01
MIN_SUPPORT_NORMAL_Z = 0.9  # within ~25 degrees of horizontal, or it is not a table


def top_surface_centre(points: np.ndarray) -> np.ndarray:
    """Centre of the uppermost surface of ``points`` (N x 3, in a frame whose +z is up).

    The height is a high percentile rather than the maximum, so one stray point cannot
    lift it; x and y are the mean of the points within ``TOP_BAND_METRES`` below it.
    """

    z = points[:, 2]
    top = float(np.percentile(z, TOP_PERCENTILE))
    cap = points[z >= top - TOP_BAND_METRES]
    return np.array([cap[:, 0].mean(), cap[:, 1].mean(), top])


def support_height_below(
    plane: SupportPlane, world_from_camera: np.ndarray, xy: np.ndarray
) -> float | None:
    """World z of the camera-frame support plane under ``xy``, or None if it is not level."""

    rotation, translation = world_from_camera[:3, :3], world_from_camera[:3, 3]
    normal_camera = np.asarray(plane.normal, dtype=np.float64)
    normal = rotation @ normal_camera
    point = rotation @ (-plane.offset_metres * normal_camera) + translation
    if abs(normal[2]) < MIN_SUPPORT_NORMAL_Z:
        return None
    dx, dy = xy[0] - point[0], xy[1] - point[1]
    return float(point[2] - (normal[0] * dx + normal[1] * dy) / normal[2])


class TargetPublisher:
    """Selected-object points -> reference frame -> target and support -> median -> ROS."""

    def __init__(
        self,
        publication: Publication,
        support_publication: Publication,
        world_from_camera: np.ndarray,
        frame_id: str,
        window: int,
        point: str,
    ) -> None:
        self.publication = publication
        self.support_publication = support_publication
        self.world_from_camera = world_from_camera
        self.camera_from_world = invert_transform(world_from_camera)
        self.frame_id = frame_id
        self.point = point
        self.recent: deque[np.ndarray] = deque(maxlen=window)
        self.recent_support: deque[float] = deque(maxlen=window)
        self.target: np.ndarray | None = None
        self.support_z: float | None = None
        self.published = 0
        self.last_problem = ""
        self._lock = threading.Lock()

    def _publish(self, publication: Publication, position: np.ndarray) -> None:
        publication.publish(
            encode_pose_stamped(
                position,
                (0.0, 0.0, 0.0, 1.0),
                frame_id=self.frame_id,
                seq=publication.next_seq(),
                stamp=time.time(),
            )
        )

    def on_geometry(self, output: GeometryOutput) -> None:
        if not output.mask.update.is_tracking:
            with self._lock:
                self.recent.clear()
                self.recent_support.clear()
                self.target = None
                self.support_z = None
            return
        geometry = output.geometry
        if geometry is None:
            self.last_problem = output.rejection.value if output.rejection else "no geometry"
            return
        rotation, translation = self.world_from_camera[:3, :3], self.world_from_camera[:3, 3]
        if self.point == "top":
            points = geometry.cloud.xyz.numpy().astype(np.float64) @ rotation.T + translation
            world = top_surface_centre(points)
        else:
            world = rotation @ np.asarray(geometry.centroid_metres, dtype=np.float64) + translation
        support = (
            None
            if geometry.support_plane is None
            else support_height_below(geometry.support_plane, self.world_from_camera, world)
        )
        with self._lock:
            self.recent.append(world)
            target = np.median(np.stack(self.recent), axis=0)
            self.target = target
            if support is not None:
                self.recent_support.append(support)
            support_z = float(np.median(self.recent_support)) if self.recent_support else None
            self.support_z = support_z
        self._publish(self.publication, target)
        if support is not None and support_z is not None:
            self._publish(self.support_publication, np.array([target[0], target[1], support_z]))
        self.published += 1
        self.last_problem = "" if support is not None else "no level support plane"

    def _pixel(self, k: PinholeIntrinsics, world: np.ndarray) -> tuple[int, int] | None:
        camera = self.camera_from_world[:3, :3] @ world + self.camera_from_world[:3, 3]
        if camera[2] <= 0.05:
            return None
        return (
            int(round(k.fx * camera[0] / camera[2] + k.cx)),
            int(round(k.fy * camera[1] / camera[2] + k.cy)),
        )

    def draw(self, image: np.ndarray, mask: MaskOutput, geometry: GeometryOutput | None) -> None:
        with self._lock:
            target = None if self.target is None else self.target.copy()
            support_z = self.support_z
        k = mask.frame.color_intrinsics
        lines: list[tuple[str, tuple[int, int, int]]] = []
        if target is not None:
            top = self._pixel(k, target)
            if top is not None:
                cv2.drawMarker(image, top, _GREEN, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
            height = ""
            if support_z is not None:
                base = self._pixel(k, np.array([target[0], target[1], support_z]))
                if top is not None and base is not None:
                    cv2.line(image, top, base, _WHITE, 1, cv2.LINE_AA)
                    cv2.circle(image, base, 5, _WHITE, 1, cv2.LINE_AA)
                height = f", {self.point} {target[2] - support_z:.3f} m above the table"
            lines.append(
                (
                    f"{self.point} in {self.frame_id}: "
                    f"{np.array2string(target, precision=3, separator=', ')} m{height}",
                    _GREEN,
                )
            )
        else:
            lines.append(("no target: click an object", _YELLOW))
        subscribers = self.publication.subscriber_count
        lines.append(
            (
                f"{self.publication.topic}: {self.published} sent, {subscribers} subscriber(s)"
                + (f"   {self.last_problem}" if self.last_problem else ""),
                _WHITE if subscribers else _YELLOW,
            )
        )
        for row, (text, colour) in enumerate(lines):
            y = image.shape[0] - 12 - 22 * (len(lines) - 1 - row)
            cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rig", required=True, help="registration rig, e.g. franka_right_arm_fr3")
    parser.add_argument("--config", default=None, help="selection YAML (default: the rig's)")
    parser.add_argument("--topic", default="/vision_pipeline/target")
    parser.add_argument("--support-topic", default="/vision_pipeline/support")
    parser.add_argument(
        "--point",
        choices=("top", "centroid"),
        default="top",
        help="top: centre of the top surface (default); centroid: mean of the visible surface",
    )
    parser.add_argument("--master-uri", default=None, help="default: the rig's ROS master")
    parser.add_argument("--window", type=int, default=5, help="median over this many frames")
    parser.add_argument("--xmlrpc-port", type=int, default=45100)
    parser.add_argument("--tcpros-port", type=int, default=45101)
    parser.add_argument("--display-scale", type=float, default=1.0)
    args = parser.parse_args(argv)

    rig = load_registration_rig(args.rig)
    calibration = load_extrinsic_file(rig.current_calibration)
    if calibration.world_frame != rig.reference_frame:
        print(
            f"{rig.current_calibration} is in {calibration.world_frame}, not {rig.reference_frame}"
        )
        return 2
    master_uri = args.master_uri or rig.joint_state.options.get("master_uri")
    if not master_uri:
        print(f"rig {rig.name} has no ROS master; pass --master-uri", file=sys.stderr)
        return 2
    config = load_object_selection_config(args.config or rig.camera_config)
    if str(config.realsense.serial_number) != rig.camera_serial:
        print(f"camera {config.realsense.serial_number} is not the rig's {rig.camera_serial}")
        return 2
    print(
        f"calibration {rig.current_calibration} ({calibration.record.get('measured_on')}): "
        f"camera at {np.round(calibration.world_from_camera[:3, 3], 3).tolist()} m in "
        f"{rig.reference_frame}",
        flush=True,
    )

    node = Ros1Node(
        str(master_uri),
        "vision_pipeline_target",
        xmlrpc_port=args.xmlrpc_port,
        tcpros_port=args.tcpros_port,
    )
    publication = node.advertise(
        args.topic, POSE_STAMPED, POSE_STAMPED_MD5, POSE_STAMPED_DEFINITION
    )
    support_publication = node.advertise(
        args.support_topic, POSE_STAMPED, POSE_STAMPED_MD5, POSE_STAMPED_DEFINITION
    )
    print(
        f"publishing {args.topic} (object {args.point}) and {args.support_topic} (table below "
        f"it), {POSE_STAMPED} in {rig.reference_frame}, as {node.caller_id} at {node.uri} "
        f"(TCPROS port {node.tcp_port}) via {master_uri}",
        flush=True,
    )
    target = TargetPublisher(
        publication,
        support_publication,
        calibration.world_from_camera,
        rig.reference_frame,
        args.window,
        args.point,
    )

    print(f"loading {config.segmenter.backend} ...", flush=True)
    segmenter = build_segmenter(config.segmenter)
    source = RealSenseSource(config.realsense)
    try:
        source.open()
    except RealSenseError as error:
        node.close()
        print(f"RealSense error: {error}", file=sys.stderr)
        return 2
    pipeline = SelectionPipeline(
        LatestRgbdCapture(source),
        SelectionSession(segmenter, config.policy),
        SelectedGeometryEstimator(config.geometry),
        live_timing=True,
        on_geometry=target.on_geometry,
    )
    view = SelectionView(pipeline, scale=args.display_scale, cloud_size=420, overlay=target.draw)
    print("left click an object to track it; c clears; q quits", flush=True)
    try:
        pipeline.start()
        run_view_loop(pipeline, view)
    except KeyboardInterrupt:
        print("\ninterrupted by operator")
    finally:
        pipeline.stop()
        source.close()
        node.close()
        cv2.destroyAllWindows()
    print(f"published {target.published} targets")
    if pipeline.error is not None:
        print(f"pipeline error: {pipeline.error!r}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
