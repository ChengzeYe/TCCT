import numpy as np
import torch
from pyronn.ct_reconstruction.geometry.geometry import Geometry
from pyronn.ct_reconstruction.helpers.filters.weights import cosine_weights_3d
from pyronn.ct_reconstruction.helpers.trajectories.circular_trajectory import circular_trajectory_2d
from pyronn.ct_reconstruction.layers.projection_2d import ParallelProjection2D

from .redundancy import compute_radon_weights_2d


def compute_grangeat_intermediate_function(projection, geometry):
    """Maps cone-beam projections to the weighted Radon-domain representation."""

    device = projection.device
    cosine = torch.tensor(cosine_weights_3d(geometry).copy(), device=device)
    projection = torch.multiply(projection, cosine)

    radon_geometry = build_radon_geometry_2d(geometry)
    radon_projector = ParallelProjection2D()
    projection = radon_projector(projection, **radon_geometry)
    projection = compute_frequency_domain_gradient_2d(projection)[1]

    weights = torch.tensor(
        compute_radon_weights_2d(
            projection.size(),
            radon_geometry,
            source_detector_distance=geometry.source_detector_distance,
        ).copy(),
        device=device,
    )
    return torch.multiply(projection, weights)


def build_radon_geometry_2d(geometry):
    """Builds the 2D Radon geometry used inside the shift-variant FBP pipeline."""

    radon_geometry = Geometry()
    number_of_projections = 360
    source_detector_distance = np.sqrt(
        np.square(geometry.detector_shape[-1] * geometry.detector_spacing[-1])
        + np.square(geometry.detector_shape[-2] * geometry.detector_spacing[-2])
    )
    detector_shape = np.ceil(
        np.sqrt(np.square(geometry.detector_shape[-1]) + np.square(geometry.detector_shape[-2]))
    ).astype(int) + 1
    detector_spacing = geometry.detector_spacing[-1]

    radon_geometry.init_from_parameters(
        volume_shape=geometry.detector_shape,
        volume_spacing=geometry.detector_spacing,
        detector_shape=[detector_shape],
        detector_spacing=[detector_spacing],
        number_of_projections=number_of_projections,
        angular_range=[0, np.pi],
        trajectory=circular_trajectory_2d,
        source_isocenter_distance=source_detector_distance // 2,
        source_detector_distance=source_detector_distance,
    )
    return radon_geometry


def compute_frequency_domain_gradient_2d(image):
    device = image.device
    image_ft = torch.fft.fft2(image)

    rows = torch.fft.fftfreq(image.shape[1])
    cols = torch.fft.fftfreq(image.shape[2])
    omega_rows = 2 * torch.pi * rows[:, None]
    omega_cols = 2 * torch.pi * cols

    gradient_filter_rows = (1j * omega_rows).to(device)
    gradient_filter_cols = (1j * omega_cols).to(device)

    derivative_rows = image_ft * gradient_filter_rows
    derivative_cols = image_ft * gradient_filter_cols

    image_derivative_rows = torch.fft.ifft2(derivative_rows).real
    image_derivative_cols = torch.fft.ifft2(derivative_cols).real
    return image_derivative_rows, image_derivative_cols
