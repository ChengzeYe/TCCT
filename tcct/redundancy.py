import numpy as np


def compute_radon_weights_2d(size, geometry, source_detector_distance):
    """Computes Defrise-Clack weighting in the 2D Radon domain."""

    detector_length = size[2]
    detector_center = -(detector_length - 1) / 2 * geometry.detector_spacing[-1]
    source_detector_distance_sq = source_detector_distance ** 2

    weights = np.zeros((geometry.number_of_projections, detector_length), dtype=np.float32)
    for view_index in range(geometry.number_of_projections):
        for detector_index in range(detector_length):
            detector_offset_sq = (detector_index * geometry.detector_spacing[-1] + detector_center) ** 2
            weights[view_index, detector_index] = (
                detector_offset_sq + source_detector_distance_sq
            ) / source_detector_distance_sq
    return np.flip(weights)


def compute_volume_weights_3d(geometry, source_detector_distance):
    """Computes the detector-distance correction used before 3D backprojection."""

    detector_center_u = -(geometry.volume_shape[-1] - 1) / 2 * geometry.volume_spacing[-1]
    detector_center_v = -(geometry.volume_shape[-2] - 1) / 2 * geometry.volume_spacing[-2]
    source_detector_distance_sq = source_detector_distance ** 2

    weights = np.zeros((geometry.volume_shape[-2], geometry.volume_shape[-1]), dtype=np.float32)
    for row_index in range(geometry.volume_shape[-2]):
        row_offset_sq = (row_index * geometry.volume_spacing[-2] + detector_center_v) ** 2
        for col_index in range(geometry.volume_shape[-1]):
            col_offset_sq = (col_index * geometry.volume_spacing[-1] + detector_center_u) ** 2
            weights[row_index, col_index] = row_offset_sq + col_offset_sq + source_detector_distance_sq

    return np.flip(weights)
