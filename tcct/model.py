import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import torchmetrics
from pyronn.ct_reconstruction.layers.backprojection_2d import ParallelBackProjection2D
from pyronn.ct_reconstruction.layers.backprojection_3d import ConeBackProjection3D
from pyronn.ct_reconstruction.layers.projection_3d import ConeProjection3D
from torch.optim import AdamW

from .geometry import Geometry
from .losses import SSIM3D
from .radon import build_radon_geometry_2d, compute_grangeat_intermediate_function
from .redundancy import compute_volume_weights_3d
from .sinusoidal_orbit import generate_sinusoidal_pose_encoding, sinusoidal_orbit
from .tc_sno import TCSNO


class TCCTModule(pl.LightningModule):
    """Lightning wrapper for TCCT training."""

    def __init__(self, learning_rate, num_data, num_epoch):
        super().__init__()
        self.num_data = num_data
        self.num_epoch = num_epoch
        self.learning_rate = learning_rate
        self.geometry = build_tcct_geometry(seed=None)

        self.model = TCCTReconstruction(self.geometry)
        self.reconstruction_loss = torch.nn.L1Loss()
        self.ssim_loss = SSIM3D(window_size=11)
        self.train_loss_metric = torchmetrics.MeanMetric()
        self.validation_loss_metric = torchmetrics.MeanMetric()
        self.train_loss_history = []
        self.validation_loss_history = []
        self.visualized_output = None
        self.visualized_ground_truth = None
        self.worst_validation_loss = None

        self.frequencies = np.arange(1.0, 9.1, 0.2)
        self.amplitudes = np.arange(0, 50.0, 1)
        self.ssim_weight = 5e-3

        print("number of orbits", len(self.frequencies))

    def forward(self, volume, seed=None):
        return self.model(volume, seed)

    def _sample_seed(self):
        frequency = float(np.random.choice(self.frequencies))
        amplitude = float(np.random.choice(self.amplitudes))
        return frequency, amplitude

    def _compute_loss(self, prediction, target):
        prediction = normalize_volume(prediction)
        target = normalize_volume(target)
        reconstruction_loss = self.reconstruction_loss(prediction, target)
        ssim_loss = 1 - self.ssim_loss(prediction.unsqueeze(0), target.unsqueeze(0))
        return reconstruction_loss + self.ssim_weight * ssim_loss, prediction, target

    def training_step(self, batch):
        seed = self._sample_seed()
        reconstruction, _ = self.forward(batch[0], seed)
        loss, _, _ = self._compute_loss(reconstruction, batch[0])
        self.train_loss_metric.update(loss)
        return loss

    def validation_step(self, batch):
        seed = self._sample_seed()
        reconstruction, _ = self.forward(batch[0], seed)
        loss, reconstruction, target = self._compute_loss(reconstruction, batch[0])
        self.validation_loss_metric.update(loss)

        if self.worst_validation_loss is None or loss > self.worst_validation_loss:
            self.worst_validation_loss = loss.detach()
            self.visualized_output = reconstruction.detach().cpu()
            self.visualized_ground_truth = target.detach().cpu()
        return loss

    def on_train_epoch_end(self):
        loss_value = self.train_loss_metric.compute().cpu().detach().numpy()
        self.log("Train Loss", float(loss_value))
        self.train_loss_history.append(loss_value)
        self.train_loss_metric.reset()

    def on_validation_epoch_end(self):
        loss_value = self.validation_loss_metric.compute().cpu().detach().numpy()
        self.log("Validation Loss", float(loss_value))
        self.validation_loss_history.append(loss_value)
        self.validation_loss_metric.reset()

        if self.current_epoch % 3 == 0 and self.visualized_output is not None and self.visualized_ground_truth is not None:
            center_slice = self.geometry.volume_shape[0] // 2
            plt.subplot(1, 2, 1)
            plt.imshow(self.visualized_output[0][center_slice].numpy(), cmap="gray")
            plt.title("Reconstruction")
            plt.subplot(1, 2, 2)
            plt.imshow(self.visualized_ground_truth[center_slice].numpy(), cmap="gray")
            plt.title("Ground Truth")
            plt.savefig("reconstructed_result.png")
            plt.clf()

            if hasattr(self.logger, "log_image"):
                self.logger.log_image(
                    key="reconstructed result",
                    images=["reconstructed_result.png"],
                    caption=[f"reconstructed_result_{self.current_epoch}"],
                )

        self.worst_validation_loss = None

    def configure_optimizers(self):
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        optimizer = AdamW(self.parameters(), lr=self.learning_rate)
        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=10)
        cosine = CosineAnnealingLR(optimizer, T_max=max(self.num_epoch - 10, 1), eta_min=1e-5)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[10])
        return [optimizer], [scheduler]


class TCCTReconstruction(torch.nn.Module):
    """TCCT reconstruction network with a fixed SV-FBP operator chain."""

    def __init__(self, geometry):
        super().__init__()
        self.geometry = geometry
        self.radon_geometry = build_radon_geometry_2d(self.geometry)
        self.backprojection_2d = ParallelBackProjection2D()
        self.backprojection_3d = ConeBackProjection3D(hardware_interp=True)
        self.redundancy_predictor = TCSNO(num_views=self.geometry.number_of_projections)
        self.relu = torch.nn.ReLU()

        volume_weights = compute_volume_weights_3d(
            self.radon_geometry,
            source_detector_distance=self.geometry.source_detector_distance,
        )
        self.register_buffer("volume_weights", torch.tensor(volume_weights.copy(), dtype=torch.float32))

    def forward(self, volume, seed):
        if seed is None:
            raise ValueError("A trajectory seed must be provided for TCCT reconstruction.")

        frequency, amplitude = seed
        pose_encoding = generate_sinusoidal_pose_encoding(
            number_of_projections=self.geometry.number_of_projections,
            frequency=frequency,
            amplitude_degrees=amplitude,
            source_isocenter_distance=self.geometry.source_isocenter_distance,
            source_detector_distance=self.geometry.source_detector_distance,
        )
        pose_encoding = torch.tensor(pose_encoding, dtype=torch.float32, device=volume.device).unsqueeze(0)

        self.geometry = build_tcct_geometry(seed)
        projections = ConeProjection3D(hardware_interp=True).forward(volume.unsqueeze(0), **self.geometry).squeeze(0)
        radon_intermediate = compute_grangeat_intermediate_function(projections, self.geometry).unsqueeze(0)

        redundancy_weights = self.redundancy_predictor(pose_encoding)
        redundancy_weights = F.interpolate(
            redundancy_weights,
            size=radon_intermediate.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        weighted_radon = torch.multiply(radon_intermediate.detach(), redundancy_weights)
        weighted_radon = compute_frequency_domain_gradient_3d(weighted_radon)[1]
        weighted_radon = torch.squeeze(weighted_radon, dim=0)

        projection = self.backprojection_2d(weighted_radon.contiguous(), **self.radon_geometry)
        projection = torch.multiply(projection, self.volume_weights.to(projection.device))
        projection = torch.unsqueeze(projection, dim=0)

        reconstruction = self.backprojection_3d(projection.contiguous(), **self.geometry)
        return self.relu(reconstruction), redundancy_weights


def normalize_volume(volume):
    denominator = torch.max(volume) - torch.min(volume)
    if torch.isclose(denominator, torch.tensor(0.0, device=volume.device)):
        return torch.zeros_like(volume)
    return (volume - torch.min(volume)) / denominator


def compute_frequency_domain_gradient_3d(image):
    device = image.device
    image_ft = torch.fft.fft2(image)

    rows = torch.fft.fftfreq(image.shape[2])
    cols = torch.fft.fftfreq(image.shape[3])
    omega_rows = 2 * torch.pi * rows[:, None]
    omega_cols = 2 * torch.pi * cols

    gradient_filter_rows = (1j * omega_rows).to(device)
    gradient_filter_cols = (1j * omega_cols).to(device)

    derivative_rows = image_ft * gradient_filter_rows
    derivative_cols = image_ft * gradient_filter_cols

    image_derivative_rows = torch.fft.ifft2(derivative_rows).real
    image_derivative_cols = torch.fft.ifft2(derivative_cols).real
    return image_derivative_rows, image_derivative_cols


def build_tcct_geometry(seed):
    geometry = Geometry()
    geometry.init_from_parameters(
        volume_shape=(128, 512, 512),
        volume_spacing=(0.25, 0.25, 0.25),
        detector_shape=(620, 480),
        detector_spacing=(0.616, 0.616),
        number_of_projections=200,
        angular_range=2 * np.pi,
        trajectory=sinusoidal_orbit,
        source_isocenter_distance=750,
        source_detector_distance=1200,
        swap_detector_axis=False,
        seed=seed,
    )
    return geometry
