"""Click an object, track it, and publish where it is in the robot's base frame over ROS 1.

    python -m vision_pipeline.apps.object_target_publisher --rig franka_right_arm_fr3

The vision side of a reach/follow demo, and nothing more: it knows no controller. The
selection pipeline (click -> EfficientTAM mask and tracking -> metric geometry, as in
``select_object``) gives the object's centroid in the camera frame; the rig's camera
calibration (``<calibration_dir>/current.json``) puts it in the rig's reference frame;
the median of the last few centroids is published as ``geometry_msgs/PoseStamped`` on
``--topic`` (default ``/vision_pipeline/target``), orientation identity, at the mask rate.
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
from vision_pipeline.perception.objects.selected_geometry import SelectedGeometryEstimator
from vision_pipeline.perception.objects.selection import SelectionSession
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


class TargetPublisher:
    """Selected-object centroid -> reference frame -> median -> PoseStamped."""

    def __init__(
        self,
        publication: Publication,
        world_from_camera: np.ndarray,
        frame_id: str,
        window: int,
    ) -> None:
        self.publication = publication
        self.world_from_camera = world_from_camera
        self.camera_from_world = invert_transform(world_from_camera)
        self.frame_id = frame_id
        self.recent: deque[np.ndarray] = deque(maxlen=window)
        self.target: np.ndarray | None = None
        self.published = 0
        self.last_problem = ""
        self._lock = threading.Lock()

    def on_geometry(self, output: GeometryOutput) -> None:
        if not output.mask.update.is_tracking:
            with self._lock:
                self.recent.clear()
                self.target = None
            return
        if output.geometry is None:
            self.last_problem = output.rejection.value if output.rejection else "no geometry"
            return
        centroid = np.asarray(output.geometry.centroid_metres, dtype=np.float64)
        world = self.world_from_camera[:3, :3] @ centroid + self.world_from_camera[:3, 3]
        with self._lock:
            self.recent.append(world)
            target = np.median(np.stack(self.recent), axis=0)
            self.target = target
        self.publication.publish(
            encode_pose_stamped(
                target,
                (0.0, 0.0, 0.0, 1.0),
                frame_id=self.frame_id,
                seq=self.publication.next_seq(),
                stamp=time.time(),
            )
        )
        self.published += 1
        self.last_problem = ""

    def draw(self, image: np.ndarray, mask: MaskOutput, geometry: GeometryOutput | None) -> None:
        with self._lock:
            target = None if self.target is None else self.target.copy()
        k = mask.frame.color_intrinsics
        lines: list[tuple[str, tuple[int, int, int]]] = []
        if target is not None:
            camera = self.camera_from_world[:3, :3] @ target + self.camera_from_world[:3, 3]
            if camera[2] > 0.05:
                u = int(round(k.fx * camera[0] / camera[2] + k.cx))
                v = int(round(k.fy * camera[1] / camera[2] + k.cy))
                cv2.drawMarker(image, (u, v), _GREEN, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
            lines.append(
                (
                    f"target in {self.frame_id}: "
                    f"{np.array2string(target, precision=3, separator=', ')} m",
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
    print(
        f"publishing {args.topic} ({POSE_STAMPED}, frame {rig.reference_frame}) as "
        f"{node.caller_id} at {node.uri} (TCPROS port {node.tcp_port}) via {master_uri}",
        flush=True,
    )
    target = TargetPublisher(
        publication, calibration.world_from_camera, rig.reference_frame, args.window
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
