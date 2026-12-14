"""Video-consistent VFI data augmentations for RTL-unchanged generalization."""
from typing import Sequence, Tuple
import random
import torch
from torch import Tensor


class RandomTemporalReverse:
    """Reverse triplet order [I0, I1, I2] <-> [I2, I1, I0] with probability p."""

    def __init__(self, p: float = 0.5):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}")
        self.p = float(p)

    def __call__(self, video: Tensor) -> Tensor:
        if self.p > 0.0 and random.random() < self.p:
            return torch.flip(video, dims=[0])
        return video


class RandomVerticalFlipVideo:
    """Flip all frames [T, C, H, W] vertically together."""

    def __init__(self, p: float = 0.5):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}")
        self.p = float(p)

    def __call__(self, video: Tensor) -> Tensor:
        if self.p > 0.0 and random.random() < self.p:
            return torch.flip(video, dims=[-2])
        return video


class RandomChannelPermute:
    """Apply one random RGB channel permutation identically across all frames."""

    _PERMS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))

    def __init__(self, p: float = 0.5):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}")
        self.p = float(p)

    def __call__(self, video: Tensor) -> Tensor:
        if self.p > 0.0 and random.random() < self.p:
            perm = self._PERMS[random.randrange(len(self._PERMS))]
            if perm != (0, 1, 2):
                return video[:, list(perm), :, :].contiguous()
        return video


class RandomPhotometricJitter:
    """Shared brightness, contrast, and gamma jitter across all frames in a clip.

    Preserves exact inter-frame photometric correspondence while exposing
    norm-free, bias-free CNNs to wide exposure and contrast domains.
    """

    def __init__(
        self,
        brightness: float = 0.25,
        contrast: float = 0.25,
        gamma: float = 0.2,
        p: float = 0.8,
    ):
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.gamma = float(gamma)
        self.p = float(p)

    def __call__(self, video: Tensor) -> Tensor:
        if self.p <= 0.0 or random.random() >= self.p:
            return video
        out = video
        if self.brightness > 0.0:
            factor = random.uniform(max(0.1, 1.0 - self.brightness), 1.0 + self.brightness)
            out = out * factor
        if self.contrast > 0.0:
            factor = random.uniform(max(0.1, 1.0 - self.contrast), 1.0 + self.contrast)
            mean = out.mean(dim=(-3, -2, -1), keepdim=True)
            out = (out - mean) * factor + mean
        out = out.clamp(0.0, 1.0)
        if self.gamma > 0.0:
            exp = random.uniform(max(0.2, 1.0 - self.gamma), 1.0 + self.gamma)
            out = out.clamp(1e-6, 1.0).pow(exp)
        return out.clamp(0.0, 1.0)


class RandomGaussianNoise:
    """Add mild Gaussian noise to input frames (denoising-VFI) or all frames."""

    def __init__(
        self,
        std_range: Tuple[float, float] = (0.002, 0.015),
        p: float = 0.3,
        inputs_only: bool = True,
    ):
        self.std_low = float(std_range[0])
        self.std_high = float(std_range[1])
        self.p = float(p)
        self.inputs_only = bool(inputs_only)

    def __call__(self, video: Tensor) -> Tensor:
        if self.p <= 0.0 or random.random() >= self.p:
            return video
        std = random.uniform(self.std_low, self.std_high)
        if std <= 0.0:
            return video
        out = video.clone()
        if self.inputs_only and out.shape[0] == 3:
            out[0] = (out[0] + torch.randn_like(out[0]) * std).clamp(0.0, 1.0)
            out[2] = (out[2] + torch.randn_like(out[2]) * std).clamp(0.0, 1.0)
        else:
            out = (out + torch.randn_like(out) * std).clamp(0.0, 1.0)
        return out


class RandomStaticFrame:
    """Replace triplet with identical copies of midpoint to stabilize zero-motion regions."""

    def __init__(self, p: float = 0.05):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1]; got {p}")
        self.p = float(p)

    def __call__(self, video: Tensor) -> Tensor:
        if self.p > 0.0 and video.shape[0] == 3 and random.random() < self.p:
            mid = video[1:2]
            return mid.expand_as(video).clone()
        return video


class RandomSeptupletStride:
    """Extract a 3-frame midpoint triplet (t-s, t, t+s) from a longer clip (e.g. Septuplet)."""

    def __init__(self, strides: Sequence[int] = (1, 2, 3), deterministic_center: bool = False):
        self.strides = tuple(int(s) for s in strides if int(s) >= 1)
        if not self.strides:
            raise ValueError("strides must contain at least one positive integer")
        self.deterministic_center = bool(deterministic_center)

    def __call__(self, video: Tensor) -> Tensor:
        t_len = video.shape[0]
        if t_len == 3:
            return video
        if t_len < 3:
            raise ValueError(f"Expected at least 3 frames, got {t_len}")
        if self.deterministic_center:
            mid = t_len // 2
            s = min(self.strides[0], mid, t_len - 1 - mid)
            return video[[mid - s, mid, mid + s]]
        valid_strides = [s for s in self.strides if 2 * s < t_len]
        s = random.choice(valid_strides) if valid_strides else 1
        center = random.randint(s, t_len - 1 - s)
        return video[[center - s, center, center + s]]
