import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1D(nn.Module):
    """Fourier layer that mixes global trajectory context along the view axis."""

    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.scale = 1 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes, dtype=torch.cfloat)
        )

    def forward(self, x):
        batch_size = x.shape[0]
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            x_ft.shape[-1],
            device=x.device,
            dtype=torch.cfloat,
        )
        out_ft[:, :, : self.modes] = torch.einsum("bix,iox->box", x_ft[:, :, : self.modes], self.weights)
        return torch.fft.irfft(out_ft, n=x.size(-1))


class TCSNO(nn.Module):
    """Trajectory-Conditioned Spectral Neural Operator from the paper."""

    def __init__(self, num_views=200, output_height=180, output_width=384, pose_dim=12, modes=32):
        super().__init__()
        self.num_views = num_views
        self.output_height = output_height
        self.output_width = output_width

        self.input_projection = nn.Sequential(
            nn.Conv1d(pose_dim, 256, kernel_size=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Conv1d(256, 512, kernel_size=1),
            nn.BatchNorm1d(512),
        )

        self.fourier_block1 = SpectralConv1D(512, 512, modes)
        self.fourier_block2 = SpectralConv1D(512, 512, modes)
        self.skip1 = nn.Conv1d(512, 512, 1)
        self.skip2 = nn.Conv1d(512, 512, 1)

        self.latent_head = nn.Sequential(
            nn.Conv1d(512, 2048, kernel_size=1),
            nn.LayerNorm([2048, num_views]),
        )

        self.decoder_input = nn.Sequential(
            nn.Linear(2048, 512 * 4 * 4),
            nn.LeakyReLU(0.2),
        )
        self.spatial_decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Upsample(size=(output_height, output_width), mode="bilinear", align_corners=True),
            nn.Conv2d(64, 1, 3, padding=1),
        )

    def decode(self, latent_sequence):
        batch_size, num_views, latent_dim = latent_sequence.shape
        decoded = self.decoder_input(latent_sequence.reshape(batch_size * num_views, latent_dim))
        decoded = decoded.view(batch_size * num_views, 512, 4, 4)
        decoded = self.spatial_decoder(decoded)
        return decoded.view(batch_size, num_views, self.output_height, self.output_width)

    def forward(self, pose_encoding):
        features = pose_encoding.transpose(1, 2).float()
        features = self.input_projection(features)

        features = F.gelu(self.fourier_block1(features) + self.skip1(features))
        features = F.gelu(self.fourier_block2(features) + self.skip2(features))

        latent_sequence = self.latent_head(features).transpose(1, 2)
        return self.decode(latent_sequence)
