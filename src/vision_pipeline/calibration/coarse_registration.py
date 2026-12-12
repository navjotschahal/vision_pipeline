"""A first camera pose with no prior guess: level the scene with the table, then search.

ICP only converges from within a few centimetres and degrees. Instead of a tape-measured
starting pose, this uses the marker plate lying on the table:

1. The plate's corners give the table plane in the camera frame. With the robot base
   standing level on the table, that fixes the camera's roll, pitch and height. What is
   left is the heading about the vertical and the position along the table: 3 numbers.
2. Depth points above the table and the posed robot model are voxelised. For each
   heading the model is rotated, and the overlap with the depth voxels is computed for
   every horizontal shift at once with an FFT cross-correlation, summed over height
   slices.
3. The best peaks are re-scored against the depth image itself. A model point that the
   camera should see is an inlier when the measured depth agrees with it, and a
   violation when the camera measured something *behind* it, i.e. it looked straight
   through where the robot would be. Walls and tables that happen to overlap the model's
   voxels fail that test.

The result is a short list of hypotheses for ICP to refine; the caller picks the one that
fits best after refinement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sfft
from scipy import ndimage

from .hand_eye import Matrix, make_transform


@dataclass(frozen=True, slots=True)
class TablePlane:
    """The table in the camera frame and the world height of the plane through ``point``."""

    normal_camera: NDArray[np.float64]  # unit, pointing up (toward the camera's side)
    point_camera: NDArray[np.float64]
    height_world: float
    rms_m: float


@dataclass(frozen=True, slots=True)
class PoseHypothesis:
    world_from_camera: Matrix
    heading_deg: float
    overlap: float
    inliers: int = 0
    violations: int = 0
    visible: int = 0

    @property
    def score(self) -> int:
        return self.inliers - 2 * self.violations


def table_plane_from_points(points_camera: NDArray[np.float64], height_world: float) -> TablePlane:
    """Least-squares plane through points lying on the table (e.g. the plate's corners)."""

    points = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] < 3:
        raise ValueError("a plane needs at least three points")
    centre = points.mean(axis=0)
    _, singular, vt = np.linalg.svd(points - centre)
    if singular[1] < 1e-6:
        raise ValueError("plane points are collinear")
    normal = vt[2] / np.linalg.norm(vt[2])
    if float(normal @ -centre) < 0.0:  # the camera is above the table
        normal = -normal
    residual = (points - centre) @ normal
    return TablePlane(normal, centre, float(height_world), float(np.sqrt(np.mean(residual**2))))


def table_plane_from_depth(
    points_camera: NDArray[np.float64],
    *,
    height_world: float = 0.0,
    max_tilt_deg: float = 60.0,
    threshold_m: float = 0.015,
    iterations: int = 400,
    seed: int = 0,
) -> tuple[TablePlane, int]:
    """The largest roughly horizontal plane in the depth (the table top), by RANSAC.

    Used when the plate is not visible. "Horizontal" means its normal is within
    ``max_tilt_deg`` of the camera's up direction (-y in the optical frame), which holds
    for a camera looking at a table rather than down at the floor. Of the horizontal
    planes the one with the most support wins: on a bench that is the table, not the
    floor. Returns the plane and its inlier count.
    """

    points = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] < 50:
        raise ValueError("too few depth points to find the table")
    rng = np.random.default_rng(seed)
    triples = points[rng.integers(0, points.shape[0], size=(iterations, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    ok = lengths > 1e-9
    normals = normals[ok] / lengths[ok, None]
    anchors = triples[ok, 0]
    flip = normals[:, 1] > 0.0  # up is -y in the optical frame
    normals[flip] = -normals[flip]
    level = -normals[:, 1] >= math.cos(math.radians(max_tilt_deg))
    normals, anchors = normals[level], anchors[level]
    if normals.shape[0] == 0:
        raise ValueError("no horizontal plane candidates; is the table in view?")
    best_count, best_mask = -1, None
    for start in range(0, normals.shape[0], 64):
        n = normals[start : start + 64]
        a = anchors[start : start + 64]
        distance = np.abs(points @ n.T - np.einsum("ij,ij->i", a, n)[None, :])
        counts = np.count_nonzero(distance < threshold_m, axis=0)
        index = int(np.argmax(counts))
        if counts[index] > best_count:
            best_count = int(counts[index])
            best_mask = distance[:, index] < threshold_m
    assert best_mask is not None
    plane = table_plane_from_points(points[best_mask], height_world)
    inliers = points[best_mask]
    residual = (inliers - plane.point_camera) @ plane.normal_camera
    keep = np.abs(residual) < threshold_m
    return table_plane_from_points(inliers[keep], height_world), int(np.count_nonzero(keep))


def _rot_z(angle: float) -> NDArray[np.float64]:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def level_frame(plane: TablePlane) -> Matrix:
    """``gravity_from_camera``: z up along the table normal, x along the camera's view.

    The origin is directly below the camera at world height ``plane.height_world`` of the
    plane, so a world pose is ``Rz(heading)`` plus a horizontal shift away from it.
    """

    up = plane.normal_camera
    forward = np.array([0.0, 0.0, 1.0]) - up[2] * up
    if np.linalg.norm(forward) < 1e-6:
        raise ValueError("the camera looks straight down; heading is undefined")
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    rotation = np.vstack((forward, left, up))
    height = plane.height_world - float(up @ plane.point_camera)
    return make_transform(rotation, np.array([0.0, 0.0, height]))


def depth_consistency(
    depth: NDArray[np.float32],
    camera_matrix: NDArray[np.float64],
    world_from_camera: Matrix,
    model_points: NDArray[np.float64],
    model_normals: NDArray[np.float64],
    *,
    tolerance_m: float = 0.02,
    tolerance_per_m2: float = 0.012,
    slack_px: int = 0,
) -> tuple[int, int, int]:
    """Inliers, free-space violations and visible model points for one camera pose.

    The tolerance grows with distance squared like stereo depth noise:
    ``max(tolerance_m, tolerance_per_m2 * z**2)``; a violation needs twice that. With
    ``slack_px`` a model point is compared with the nearest and farthest depth in a
    window around its pixel instead: it is an inlier if its depth lies in that range,
    and seen through only if everything in the window is behind it. That keeps a pose a
    few centimetres off from being punished along every silhouette edge, which is what
    a coarse candidate needs; the exact test (``slack_px=0``) judges refined poses.
    """

    rotation, translation = world_from_camera[:3, :3], world_from_camera[:3, 3]
    facing = np.einsum("ij,ij->i", model_normals, translation - model_points) > 0.0
    camera = (model_points[facing] - translation) @ rotation
    z = camera[:, 2]
    front = z > 0.1
    camera, z = camera[front], z[front]
    height, width = depth.shape
    u = np.rint(camera_matrix[0, 0] * camera[:, 0] / z + camera_matrix[0, 2]).astype(np.int64)
    v = np.rint(camera_matrix[1, 1] * camera[:, 1] / z + camera_matrix[1, 2]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z = u[inside], v[inside], z[inside]
    if slack_px > 0:
        size = 2 * slack_px + 1
        missing = ~(depth > 0)
        near_image = ndimage.minimum_filter(np.where(missing, np.inf, depth), size=size)
        far_image = ndimage.maximum_filter(np.where(missing, 0.0, depth), size=size)
        near = near_image[v, u].astype(np.float64)
        far = far_image[v, u].astype(np.float64)
        valid = np.isfinite(near) & (far > 0.0)
        near, far, z = near[valid], far[valid], z[valid]
        tolerance = np.maximum(tolerance_m, tolerance_per_m2 * z**2)
        inliers = int(np.count_nonzero((z >= near - tolerance) & (z <= far + tolerance)))
        violations = int(np.count_nonzero(near > z + 2.0 * tolerance))
        return inliers, violations, int(z.size)
    observed = depth[v, u].astype(np.float64)
    valid = observed > 0.0
    observed, z = observed[valid], z[valid]
    tolerance = np.maximum(tolerance_m, tolerance_per_m2 * z**2)
    difference = observed - z
    inliers = int(np.count_nonzero(np.abs(difference) < tolerance))
    violations = int(np.count_nonzero(difference > 2.0 * tolerance))
    return inliers, violations, int(z.size)


def _voxelise(
    points_xy: NDArray[np.float64],
    z_index: NDArray[np.int64],
    origin: NDArray[np.float64],
    shape: tuple[int, int, int],
    voxel: float,
) -> NDArray[np.float32]:
    grid = np.zeros(shape, dtype=np.float32)
    ij = np.floor((points_xy - origin) / voxel).astype(np.int64)
    keep = (ij[:, 0] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[2])
    grid[z_index[keep], ij[keep, 0], ij[keep, 1]] = 1.0
    return grid


def search_level_pose(
    points_camera: NDArray[np.float64],
    plane: TablePlane,
    model_points_world: NDArray[np.float64],
    *,
    voxel_m: float = 0.03,
    heading_step_deg: float = 3.0,
    z_range_m: tuple[float, float] = (0.03, 1.4),
    max_range_m: float = 5.0,
    peaks_per_heading: int = 3,
    top_k: int = 40,
) -> list[PoseHypothesis]:
    """Candidate ``world_from_camera`` poses sorted by voxel overlap (best first)."""

    gravity_from_camera = level_frame(plane)
    gravity = points_camera @ gravity_from_camera[:3, :3].T + gravity_from_camera[:3, 3]
    z_lo, z_hi = z_range_m
    slices = int(math.ceil((z_hi - z_lo) / voxel_m))
    keep = (
        (gravity[:, 2] >= z_lo)
        & (gravity[:, 2] < z_hi)
        & (np.hypot(gravity[:, 0], gravity[:, 1]) <= max_range_m)
    )
    gravity = gravity[keep]
    model = np.asarray(model_points_world, dtype=np.float64)
    model = model[(model[:, 2] >= z_lo) & (model[:, 2] < z_hi)]
    if gravity.shape[0] < 100 or model.shape[0] < 100:
        raise ValueError(
            f"too little to search: {gravity.shape[0]} depth points and {model.shape[0]} model "
            f"points between {z_lo:.2f} and {z_hi:.2f} m above the table"
        )
    obs_origin = np.floor(gravity[:, :2].min(axis=0) / voxel_m) * voxel_m
    obs_cells = np.floor((gravity[:, :2].max(axis=0) - obs_origin) / voxel_m).astype(int) + 1
    obs_z = np.floor((gravity[:, 2] - z_lo) / voxel_m).astype(np.int64)
    observed = _voxelise(
        gravity[:, :2], obs_z, obs_origin, (slices, int(obs_cells[0]), int(obs_cells[1])), voxel_m
    )
    # Tolerate a voxel of misalignment, the heading step and an unknown plate height.
    observed = ndimage.maximum_filter(observed, size=(3, 3, 3))

    centre = model[:, :2].mean(axis=0)
    radius = float(np.max(np.linalg.norm(model[:, :2] - centre, axis=1))) + voxel_m
    model_cells = int(math.ceil(2.0 * radius / voxel_m)) + 1
    model_z = np.floor((model[:, 2] - z_lo) / voxel_m).astype(np.int64)
    p = sfft.next_fast_len(int(obs_cells[0]) + model_cells, real=True)
    q = sfft.next_fast_len(int(obs_cells[1]) + model_cells, real=True)
    observed_f = sfft.rfft2(observed, s=(p, q), axes=(1, 2), workers=-1)

    candidates: list[tuple[float, float, NDArray[np.float64]]] = []
    headings = np.deg2rad(np.arange(0.0, 360.0, heading_step_deg))
    for heading in headings:
        # Model into the level frame up to a shift: M = Rz(-heading) W.
        rotation = _rot_z(-heading)[:2, :2]
        rotated = model[:, :2] @ rotation.T
        model_origin = np.floor((rotation @ centre - radius) / voxel_m) * voxel_m
        grid = _voxelise(
            rotated, model_z, model_origin, (slices, model_cells, model_cells), voxel_m
        )
        model_f = sfft.rfft2(grid, s=(p, q), axes=(1, 2), workers=-1)
        correlation = sfft.irfft2(
            np.sum(observed_f * np.conj(model_f), axis=0), s=(p, q), workers=-1
        )
        local_max = ndimage.maximum_filter(correlation, size=7, mode="wrap")
        peaks = np.flatnonzero((correlation == local_max) & (correlation > 0.5))
        if peaks.size == 0:
            continue
        best = peaks[np.argsort(correlation.ravel()[peaks])[::-1][:peaks_per_heading]]
        for flat in best:
            i, j = np.unravel_index(flat, correlation.shape)
            d = np.array([i if i < p - model_cells else i - p, j if j < q - model_cells else j - q])
            shift = obs_origin - model_origin + voxel_m * d
            candidates.append((float(correlation[i, j]), float(heading), shift))
    candidates.sort(key=lambda item: item[0], reverse=True)

    hypotheses: list[PoseHypothesis] = []
    for overlap, heading, shift in candidates[:top_k]:
        # G = Rz(-h) W + u  =>  W = Rz(h) (G - u) = Rz(h) R0 c + Rz(h) (t0 - u)
        turn = _rot_z(heading)
        rotation = turn @ gravity_from_camera[:3, :3]
        offset = gravity_from_camera[:3, 3] - np.array([shift[0], shift[1], 0.0])
        world_from_camera = make_transform(rotation, turn @ offset)
        hypotheses.append(PoseHypothesis(world_from_camera, math.degrees(heading), overlap))
    return hypotheses


def rescore(
    hypotheses: list[PoseHypothesis],
    depth: NDArray[np.float32],
    camera_matrix: NDArray[np.float64],
    model_points_world: NDArray[np.float64],
    model_normals_world: NDArray[np.float64],
    *,
    max_points: int = 30_000,
    seed: int = 0,
    slack_px: int = 12,
    distinct_mm: float = 60.0,
    distinct_deg: float = 6.0,
) -> list[PoseHypothesis]:
    """The hypotheses re-scored against the depth image, best first.

    Candidates within ``distinct_mm`` and ``distinct_deg`` of a better one are dropped,
    so the list holds separate basins for ICP rather than one basin many times.
    """

    points, normals = model_points_world, model_normals_world
    if points.shape[0] > max_points:
        chosen = np.random.default_rng(seed).choice(points.shape[0], max_points, replace=False)
        points, normals = points[chosen], normals[chosen]
    scored = []
    for hypothesis in hypotheses:
        # A fixed tolerance near the coarse pose error: one that grows with depth would
        # favour hypotheses that put the robot too far from the camera.
        inliers, violations, visible = depth_consistency(
            depth,
            camera_matrix,
            hypothesis.world_from_camera,
            points,
            normals,
            tolerance_m=0.05,
            tolerance_per_m2=0.0,
            slack_px=slack_px,
        )
        scored.append(
            PoseHypothesis(
                hypothesis.world_from_camera,
                hypothesis.heading_deg,
                hypothesis.overlap,
                inliers,
                violations,
                visible,
            )
        )
    scored.sort(key=lambda item: item.score, reverse=True)
    distinct: list[PoseHypothesis] = []
    for hypothesis in scored:
        duplicate = False
        for kept in distinct:
            delta = np.linalg.inv(kept.world_from_camera) @ hypothesis.world_from_camera
            angle = math.degrees(
                math.acos(max(-1.0, min(1.0, (float(np.trace(delta[:3, :3])) - 1.0) / 2.0)))
            )
            if np.linalg.norm(delta[:3, 3]) * 1e3 < distinct_mm and angle < distinct_deg:
                duplicate = True
                break
        if not duplicate:
            distinct.append(hypothesis)
    return distinct


__all__ = [
    "PoseHypothesis",
    "TablePlane",
    "depth_consistency",
    "level_frame",
    "rescore",
    "search_level_pose",
    "table_plane_from_depth",
    "table_plane_from_points",
]
