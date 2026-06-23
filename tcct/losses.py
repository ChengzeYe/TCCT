import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from math import exp


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def create_window_3D(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t())
    _3D_window = _1D_window.mm(_2D_window.reshape(1, -1)).reshape(window_size, window_size,
                                                                  window_size).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_3D_window.expand(channel, 1, window_size, window_size, window_size).contiguous())
    return window


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)

            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)

            self.window = window
            self.channel = channel

        return _ssim(img1, img2, window, self.window_size, channel, self.size_average)


class SSIM3D(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIM3D, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window_3D(window_size, self.channel)

    def forward(self, img1, img2):
        (_, channel, _, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window_3D(self.window_size, channel)

            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)

            self.window = window
            self.channel = channel

        return _ssim_3D(img1, img2, window, self.window_size, channel, self.size_average)


def ssim(img1, img2, window_size=11, size_average=True):
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def ssim3D(img1, img2, window_size=11, size_average=True):
    (_, channel, _, _, _) = img1.size()
    window = create_window_3D(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim_3D(img1, img2, window, window_size, channel, size_average)


def _ssim_3D(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv3d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv3d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)

    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv3d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv3d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv3d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


import torch
import torch.nn.functional as F


def smoothness_loss(
    w: torch.Tensor,
    lambda_n: float = 1.0,
    lambda_u: float = 1.0,
    lambda_v: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Smoothness regularization for weight field w.

    Args:
        w: Tensor of shape [B, N, U, V]
        lambda_n: weight for view-direction smoothness
        lambda_u: weight for detector-u smoothness
        lambda_v: weight for detector-v smoothness
        reduction: "mean" or "sum"

    Returns:
        Scalar tensor
    """
    if w.ndim != 4:
        raise ValueError(f"Expected w to have shape [B, N, U, V], got {w.shape}")

    dn = w[:, 1:, :, :] - w[:, :-1, :, :]
    du = w[:, :, 1:, :] - w[:, :, :-1, :]
    dv = w[:, :, :, 1:] - w[:, :, :, :-1]

    loss_n = dn.pow(2)
    loss_u = du.pow(2)
    loss_v = dv.pow(2)

    if reduction == "mean":
        loss_n = loss_n.mean()
        loss_u = loss_u.mean()
        loss_v = loss_v.mean()
    elif reduction == "sum":
        loss_n = loss_n.sum()
        loss_u = loss_u.sum()
        loss_v = loss_v.sum()
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")

    return lambda_n * loss_n + lambda_u * loss_u + lambda_v * loss_v

def total_variation_loss(
    w: torch.Tensor,
    epsilon: float = 1e-6,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Isotropic 3D TV loss over [N, U, V] dimensions for w.

    Args:
        w: Tensor of shape [B, N, U, V]
        epsilon: numerical stability
        reduction: "mean" or "sum"

    Returns:
        Scalar tensor
    """
    if w.ndim != 4:
        raise ValueError(f"Expected w to have shape [B, N, U, V], got {w.shape}")

    dn = w[:, 1:, :-1, :-1] - w[:, :-1, :-1, :-1]
    du = w[:, :-1, 1:, :-1] - w[:, :-1, :-1, :-1]
    dv = w[:, :-1, :-1, 1:] - w[:, :-1, :-1, :-1]

    tv = torch.sqrt(dn.pow(2) + du.pow(2) + dv.pow(2) + epsilon)

    if reduction == "mean":
        return tv.mean()
    elif reduction == "sum":
        return tv.sum()
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")
    


def perturb_trajectory(
    freq,
    amp,
    freq_step=0.2,
    amp_step=1.0):
    
    # 在 [-step/2, +step/2] 范围内随机摆动
    sign_f = np.random.uniform(-freq_step/2, freq_step/2)
    sign_a = np.random.uniform(-amp_step/2, amp_step/2)
    
    freq_pert = freq + sign_f
    amp_pert = amp + sign_a

    return freq_pert, amp_pert


def parameter_consistency_loss(w, w_pert, freq, freq_pert, amp, amp_pert, beta_amp=0.05, eps=1e-6):
    """
    freq, freq_pert, amp, amp_pert are scalars
    w, w_pert are tensors
    """

    weight_diff = (w - w_pert).abs().mean()

    df = abs(freq - freq_pert)
    da = abs(amp - amp_pert)

    param_dist = df + beta_amp * da

    return weight_diff / (param_dist + eps)
