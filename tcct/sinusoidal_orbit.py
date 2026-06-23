import numpy as np


def _sample_sinusoidal_views(
    number_of_projections,
    angular_range,
    frequency,
    amplitude_degrees,
    source_isocenter_distance,
    source_detector_distance,
):
    current_angle = angular_range[0]
    angular_increment = (angular_range[1] - angular_range[0]) / number_of_projections
    max_tilt = np.deg2rad(amplitude_degrees)

    for _ in range(number_of_projections):
        tilt = max_tilt * np.cos(frequency * current_angle)
        source = np.array(
            [
                source_isocenter_distance * np.cos(current_angle) * np.cos(tilt),
                source_isocenter_distance * np.sin(current_angle) * np.cos(tilt),
                source_isocenter_distance * np.sin(tilt),
            ]
        )
        ray_direction = -source / np.linalg.norm(source)
        detector_u = np.cross(-np.array([np.cos(current_angle), np.sin(current_angle), 0]), np.array([0, 0, -1]))
        detector_v = np.cross(ray_direction, detector_u)
        detector_center = (source_detector_distance - source_isocenter_distance) * ray_direction
        yield source, detector_center, detector_u, -detector_v
        current_angle += angular_increment


def generate_sinusoidal_pose_encoding(
    number_of_projections,
    frequency,
    amplitude_degrees,
    source_isocenter_distance,
    source_detector_distance,
    angular_range=(-np.pi, np.pi),
):
    """Encodes each view as [source, detector, u, v] following the paper."""

    encodings = []
    for source, detector_center, detector_u, detector_v in _sample_sinusoidal_views(
        number_of_projections=number_of_projections,
        angular_range=angular_range,
        frequency=frequency,
        amplitude_degrees=amplitude_degrees,
        source_isocenter_distance=source_isocenter_distance,
        source_detector_distance=source_detector_distance,
    ):
        encoding = np.concatenate(
            (
                source / np.linalg.norm(source),
                detector_center / np.linalg.norm(detector_center),
                detector_u,
                detector_v,
            ),
            axis=0,
        )
        encodings.append(encoding)
    return np.stack(encodings, axis=0)


def sinusoidal_orbit(
    volume_spacing,
    detector_shape,
    source_isocenter_distance,
    source_detector_distance,
    angular_range=(-np.pi, np.pi),
    number_of_projections=400,
    seed=(5.0, 10.0),
    enc=False,
    **kwargs,
):
    """Builds a sinusoidal non-circular orbit and its projection matrices."""

    if seed is None:
        return None

    frequency, amplitude_degrees = seed
    detector_left_corner_transform = np.eye(3)
    detector_left_corner_transform[0, 2] = +(float(detector_shape[-1]) - 1.0) / 2.0
    detector_left_corner_transform[1, 2] = +(float(detector_shape[-2]) - 1.0) / 2.0
    detector_left_corner_transform[1, 1] *= -1

    projection_matrices = np.zeros((number_of_projections, 3, 4))
    pose_encodings = []

    for view_index, (source, detector_center, detector_u, detector_v) in enumerate(
        _sample_sinusoidal_views(
            number_of_projections=number_of_projections,
            angular_range=angular_range,
            frequency=frequency,
            amplitude_degrees=amplitude_degrees,
            source_isocenter_distance=source_isocenter_distance,
            source_detector_distance=source_detector_distance,
        )
    ):
        source_center_in_voxel = source / volume_spacing[0]
        detector_center_in_voxel = detector_center / volume_spacing[0]

        pose_encodings.append(
            np.concatenate(
                (
                    source / np.linalg.norm(source),
                    detector_center / np.linalg.norm(detector_center),
                    detector_u,
                    detector_v,
                ),
                axis=0,
            )
        )

        magnification = source_detector_distance / source_isocenter_distance
        detector_u_scaled = detector_u / magnification
        detector_v_scaled = detector_v / magnification
        source_detector_vector = detector_center_in_voxel - source_center_in_voxel

        basis = np.column_stack((detector_u_scaled, detector_v_scaled, source_detector_vector))
        basis_inverse = np.linalg.inv(basis)
        translation = basis_inverse @ (-source_center_in_voxel)
        projection_matrix = np.column_stack((basis_inverse, translation))
        projection_matrices[view_index] = detector_left_corner_transform @ projection_matrix

    if enc:
        return np.stack(pose_encodings, axis=0)
    return projection_matrices
