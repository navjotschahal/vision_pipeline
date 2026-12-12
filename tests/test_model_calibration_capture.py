import warnings

import cv2
import numpy as np

from vision_pipeline.apps.openarm_model_calibration import median_depth, plate_world_from_camera
from vision_pipeline.calibration.hand_eye import invert_transform, make_transform


def test_missing_depth_is_zero_without_warning_or_infinite_values():
    frames = [np.array([[0, np.nan, np.inf, 1.0]], dtype=np.float32) for _ in range(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = median_depth(frames, 3)
    np.testing.assert_array_equal(result, [[0, 0, 0, 1]])


def test_slanted_camera_is_recovered_from_plate():
    points = np.array([[0, 0, 0], [0.142, 0, 0], [0, 0.224, 0], [0.142, 0.224, 0]])
    options = dict(
        contact_x_m=0.095, margin_m=0.01, lateral_m=0.0, thickness_m=0.032, long_side_along="y"
    )
    _, board, _ = plate_world_from_camera(np.eye(4), points, np.eye(4), **options)
    rotation, _ = cv2.Rodrigues(np.array([0.1, -0.2, 0.7]))
    camera = make_transform(rotation, np.array([0.94, 0.84, 0.74]))
    observed = invert_transform(camera) @ board
    solved, _, deviation = plate_world_from_camera(observed, points, np.eye(4), **options)
    np.testing.assert_allclose(solved, camera, atol=1e-10)
    assert deviation > 10
