import torch
import torch.nn as nn
import torch.nn.functional as F


def gauss_kernel(channels=3, device=None, dtype=torch.float32):
    kernel = torch.tensor([[1., 4., 6., 4., 1.],
                           [4., 16., 24., 16., 4.],
                           [6., 24., 36., 24., 6.],
                           [4., 16., 24., 16., 4.],
                           [1., 4., 6., 4., 1.]], device=device, dtype=dtype)
    kernel = kernel / 256.0
    return kernel.repeat(channels, 1, 1, 1)


def downsample(x):
    return x[:, :, ::2, ::2]


def upsample(x, kernel):
    cc = torch.cat([x, torch.zeros_like(x)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
    cc = cc.permute(0, 1, 3, 2)
    cc = torch.cat([cc, x.new_zeros(x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
    x_up = cc.permute(0, 1, 3, 2)
    return conv_gauss(x_up, 4.0 * kernel)


def conv_gauss(img, kernel):
    pad_mode = 'reflect' if (img.shape[-2] > 2 and img.shape[-1] > 2) else 'replicate'
    img = F.pad(img, (2, 2, 2, 2), mode=pad_mode)
    return F.conv2d(img, kernel, groups=img.shape[1])


def laplacian_pyramid(img, kernel, max_levels=3):
    current = img
    pyr = []
    for _ in range(max_levels):
        filtered = conv_gauss(current, kernel)
        down = downsample(filtered)
        up = upsample(down, kernel)
        # Handle odd spatial dims cleanly by slicing up to current size.
        up = up[:, :, :current.shape[2], :current.shape[3]]
        pyr.append(current - up)
        current = down
    return pyr


class LapLoss(nn.Module):
    def __init__(self, max_levels=5, channels=3):
        super().__init__()
        self.max_levels = max_levels
        self.register_buffer("gauss_kernel", gauss_kernel(channels=channels), persistent=False)

    def forward(self, input, target):
        kernel = self.gauss_kernel.to(device=input.device, dtype=input.dtype)
        pyr_input = laplacian_pyramid(img=input, kernel=kernel, max_levels=self.max_levels)
        pyr_target = laplacian_pyramid(img=target, kernel=kernel, max_levels=self.max_levels)
        return sum(F.l1_loss(a, b) for a, b in zip(pyr_input, pyr_target))


class Ternary(nn.Module):
    """Illumination-invariant 7x7 Census / Ternary structural loss."""

    def __init__(self, device=None, patch_size=7, reduction="mean"):
        super().__init__()
        self.patch_size = int(patch_size)
        self.reduction = reduction
        out_channels = self.patch_size * self.patch_size
        eye = torch.eye(out_channels, dtype=torch.float32).reshape(out_channels, 1, self.patch_size, self.patch_size)
        if device is not None:
            eye = eye.to(device)
        self.register_buffer("w", eye, persistent=False)

    def transform(self, img):
        pad = self.patch_size // 2
        patches = F.conv2d(img, self.w.to(device=img.device, dtype=img.dtype), padding=pad, bias=None)
        transf = patches - img
        return transf / torch.sqrt(0.81 + transf * transf)

    @staticmethod
    def rgb2gray(rgb):
        r, g, b = rgb[:, 0:1, :, :], rgb[:, 1:2, :, :], rgb[:, 2:3, :, :]
        return 0.2989 * r + 0.5870 * g + 0.1140 * b

    @staticmethod
    def hamming(t1, t2):
        dist = (t1 - t2) ** 2
        return torch.mean(dist / (0.1 + dist), 1, True)

    @staticmethod
    def valid_mask(t, padding):
        n, _, h, w = t.size()
        if h <= 2 * padding or w <= 2 * padding:
            return torch.ones((n, 1, h, w), device=t.device, dtype=t.dtype)
        inner = torch.ones((n, 1, h - 2 * padding, w - 2 * padding), device=t.device, dtype=t.dtype)
        return F.pad(inner, [padding] * 4)

    def forward(self, img0, img1):
        t0 = self.transform(self.rgb2gray(img0))
        t1 = self.transform(self.rgb2gray(img1))
        loss_map = self.hamming(t0, t1) * self.valid_mask(t0, 1)
        if self.reduction == "none":
            return loss_map
        return loss_map.mean()
