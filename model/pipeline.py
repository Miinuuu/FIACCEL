"""Three-channel midpoint flow/mask synthesis and explicit video-stream state."""
import torch
from torch import nn
from torch.nn import functional as F

SCALE_MODES = ("none", "rgb", "flow")
DOWNSCALE_MODES = ("bilinear", "area", "bicubic")
UPSCALE_MODES = ("bilinear", "bicubic")


def _grid(height, width, reference):
    x = torch.linspace(-1, 1, width, device=reference.device, dtype=reference.dtype)
    y = torch.linspace(-1, 1, height, device=reference.device, dtype=reference.dtype)
    gy, gx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((gx, gy), dim=-1).unsqueeze(0)


def warp(image, pixel_flow):
    """Compatibility helper for a displacement measured in pixels."""
    height, width = image.shape[-2:]
    denominator = image.new_tensor((max(width-1, 1)/2, max(height-1, 1)/2))
    coordinates = _grid(height, width, image) + pixel_flow.permute(0, 2, 3, 1) / denominator
    return F.grid_sample(image, coordinates, mode='bilinear', padding_mode='border', align_corners=True)


def _validate_scale_options(scale_mode, infer_size, scale_factor, downscale_mode, upscale_mode, align_to):
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"Unsupported scale_mode {scale_mode!r}; expected one of {SCALE_MODES}")
    if downscale_mode not in DOWNSCALE_MODES:
        raise ValueError(f"Unsupported downscale_mode {downscale_mode!r}; expected one of {DOWNSCALE_MODES}")
    if upscale_mode not in UPSCALE_MODES:
        raise ValueError(f"Unsupported upscale_mode {upscale_mode!r}; expected one of {UPSCALE_MODES}")
    if infer_size is not None and scale_factor is not None:
        raise ValueError("Specify either infer_size or scale_factor, not both")
    if infer_size is not None:
        if len(infer_size) != 2 or any(type(v) is not int or v < 1 for v in infer_size):
            raise ValueError(f"infer_size must be a pair of positive integers (H, W); got {infer_size!r}")
        infer_size = (int(infer_size[0]), int(infer_size[1]))
    if scale_factor is not None:
        scale_factor = float(scale_factor)
        if not (0.0 < scale_factor <= 1.0):
            raise ValueError(f"scale_factor must be in (0, 1]; got {scale_factor!r}")
    if type(align_to) is not int or align_to < 1:
        raise ValueError(f"align_to must be a positive integer; got {align_to!r}")
    return scale_mode, infer_size, scale_factor, downscale_mode, upscale_mode, align_to


def resolve_infer_size(height, width, infer_size=None, scale_factor=None, align_to=8):
    """Resolve low-resolution inference dimensions (H, W) for scaled inference."""
    if height < 1 or width < 1:
        raise ValueError(f"Input dimensions must be positive; got {(height, width)!r}")
    if infer_size is not None and scale_factor is not None:
        raise ValueError("Specify either infer_size or scale_factor, not both")
    if infer_size is not None:
        ih, iw = int(infer_size[0]), int(infer_size[1])
        if ih < 1 or iw < 1:
            raise ValueError(f"infer_size must be positive; got {infer_size!r}")
        return ih, iw
    if scale_factor is not None:
        sf = float(scale_factor)
        if not (0.0 < sf <= 1.0):
            raise ValueError(f"scale_factor must be in (0, 1]; got {scale_factor!r}")
        if sf == 1.0:
            return height, width

        def scaled_dim(dim):
            target = dim * sf
            if dim >= align_to and align_to > 1:
                aligned = max(align_to, int(round(target / align_to)) * align_to)
                return min(dim, aligned)
            return max(1, min(dim, int(round(target))))

        return scaled_dim(height), scaled_dim(width)
    return height, width


def _resize_rgb(image, size, mode):
    if image.shape[-2:] == size:
        return image
    if mode == "area":
        return F.interpolate(image, size=size, mode="area").clamp(0.0, 1.0)
    return F.interpolate(image, size=size, mode=mode, align_corners=False).clamp(0.0, 1.0)


def _upscale_flow(flow, expected_lr_size, target_size, mode):
    ih, iw = expected_lr_size
    if flow.ndim != 4 or flow.shape[1] != 3 or flow.shape[-2] < ih or flow.shape[-1] < iw:
        raise ValueError('Expected three flow_x/flow_y/mask channels at low-res inference resolution')
    flow = flow[:, :, :ih, :iw]
    if flow.shape[-2:] == target_size:
        return flow.clamp(-1.0, 1.0)
    return F.interpolate(flow, size=target_size, mode=mode, align_corners=True).clamp(-1.0, 1.0)


class FIACCELPipeline(nn.Module):
    """[flow_x, flow_y, mask] HardTanh output, matching the RTL synthesizer.

    Optional high-resolution scaled inference modes:
      - ``scale_mode="none"``: native full-resolution inference (default).
      - ``scale_mode="rgb"``: downscale RGB -> infer & synthesize at low-res -> upscale RGB midpoint.
      - ``scale_mode="flow"``: downscale RGB -> infer low-res flow/mask -> upscale flow/mask -> warp original HR frames.
    """

    def __init__(
        self,
        flow_estimation,
        scale_mode="none",
        infer_size=None,
        scale_factor=None,
        downscale_mode="bilinear",
        upscale_mode="bilinear",
        align_to=8,
    ):
        super().__init__()
        (
            self.scale_mode,
            self.infer_size,
            self.scale_factor,
            self.downscale_mode,
            self.upscale_mode,
            self.align_to,
        ) = _validate_scale_options(
            scale_mode, infer_size, scale_factor, downscale_mode, upscale_mode, align_to
        )
        self.flow_estimation = flow_estimation
        self.register_buffer('_previous_frame', None, persistent=False)
        self.register_buffer('_previous_lr_frame', None, persistent=False)
        self._stream_scale_config = None

    def _effective_scale(
        self,
        height,
        width,
        scale_mode=None,
        infer_size=None,
        scale_factor=None,
        downscale_mode=None,
        upscale_mode=None,
        align_to=None,
    ):
        eff_mode = self.scale_mode if scale_mode is None else scale_mode
        eff_down = self.downscale_mode if downscale_mode is None else downscale_mode
        eff_up = self.upscale_mode if upscale_mode is None else upscale_mode
        eff_align = self.align_to if align_to is None else align_to
        if infer_size is not None and scale_factor is not None:
            raise ValueError("Specify either infer_size or scale_factor, not both")
        if infer_size is not None:
            eff_size, eff_factor = infer_size, None
        elif scale_factor is not None:
            eff_size, eff_factor = None, scale_factor
        else:
            eff_size, eff_factor = self.infer_size, self.scale_factor
        eff_mode, eff_size, eff_factor, eff_down, eff_up, eff_align = _validate_scale_options(
            eff_mode, eff_size, eff_factor, eff_down, eff_up, eff_align
        )
        if eff_mode == "none":
            return "none", (height, width), eff_down, eff_up
        target_size = resolve_infer_size(
            height, width, infer_size=eff_size, scale_factor=eff_factor, align_to=eff_align
        )
        if target_size == (height, width):
            return "none", target_size, eff_down, eff_up
        return eff_mode, target_size, eff_down, eff_up

    @staticmethod
    def meshgrid(height, width, device=None, dtype=None):
        reference = torch.empty((), device=device, dtype=dtype)
        grid = _grid(height, width, reference)
        return grid[..., 0], grid[..., 1]

    @staticmethod
    def synthesize(previous, current, out):
        if previous.shape != current.shape or previous.ndim != 4 or previous.shape[1] != 3:
            raise ValueError('Expected equally shaped RGB [B,3,H,W] frames')
        height, width = previous.shape[-2:]
        if (out.ndim != 4 or out.shape[1] != 3 or out.shape[0] != previous.shape[0]
                or out.shape[-2] < height or out.shape[-1] < width):
            raise ValueError('Expected three flow_x/flow_y/mask channels at input resolution')
        # Stride-2 layers round odd dimensions up; retain the original image.
        out = out[:, :, :height, :width]
        half_flow = 0.5 * out[:, :2].permute(0, 2, 3, 1)
        grid = _grid(height, width, previous)
        warped_previous = F.grid_sample(previous, grid-half_flow, mode='bilinear',
                                        padding_mode='border', align_corners=True)
        warped_current = F.grid_sample(current, grid+half_flow, mode='bilinear',
                                       padding_mode='border', align_corners=True)
        alpha = (1.0 + out[:, 2:3]) * 0.5
        return (warped_previous*alpha + warped_current*(1.0-alpha)).clamp(0, 1)

    def _synthesize_output(self, previous, current, out):
        return self.synthesize(previous, current, out)

    def _rescale_upscaled_flow(self, out_hr, lr_size, hr_size):
        return out_hr

    def interpolate(
        self,
        previous,
        current,
        *,
        scale_mode=None,
        infer_size=None,
        scale_factor=None,
        downscale_mode=None,
        upscale_mode=None,
        align_to=None,
    ):
        """Stateless pair path for training and independent clips."""
        if previous.shape != current.shape or previous.ndim != 4 or previous.shape[1] != 3:
            raise ValueError('Expected equally shaped RGB [B,3,H,W] frames')
        height, width = previous.shape[-2:]
        eff_mode, target_size, eff_down, eff_up = self._effective_scale(
            height, width,
            scale_mode=scale_mode, infer_size=infer_size, scale_factor=scale_factor,
            downscale_mode=downscale_mode, upscale_mode=upscale_mode, align_to=align_to,
        )
        if eff_mode == "none":
            return self._synthesize_output(previous, current, self.flow_estimation(previous, current))
        prev_lr = _resize_rgb(previous, target_size, eff_down)
        curr_lr = _resize_rgb(current, target_size, eff_down)
        out_lr = self.flow_estimation(prev_lr, curr_lr)
        if eff_mode == "rgb":
            mid_lr = self._synthesize_output(prev_lr, curr_lr, out_lr)
            return _resize_rgb(mid_lr, (height, width), eff_up)
        out_hr = _upscale_flow(out_lr, target_size, (height, width), eff_up)
        out_hr = self._rescale_upscaled_flow(out_hr, target_size, (height, width))
        return self._synthesize_output(previous, current, out_hr)

    def forward(self, video):
        images = video.video_tensor
        return self.interpolate(images[:, 0], images[:, 2])

    def reset_stream(self):
        self.flow_estimation.reset_stream()
        self._previous_frame = None
        self._previous_lr_frame = None
        self._stream_scale_config = None

    @torch.no_grad()
    def forward_frame(
        self,
        frame,
        timestep=0.5,
        *,
        scale_mode=None,
        infer_size=None,
        scale_factor=None,
        downscale_mode=None,
        upscale_mode=None,
        align_to=None,
    ):
        """Warm one frame, then synthesize each adjacent frame pair using FMR."""
        if frame.ndim != 4 or frame.shape[1] != 3:
            raise ValueError('Expected RGB frames with shape [B,3,H,W]')
        height, width = frame.shape[-2:]
        eff_mode, target_size, eff_down, eff_up = self._effective_scale(
            height, width,
            scale_mode=scale_mode, infer_size=infer_size, scale_factor=scale_factor,
            downscale_mode=downscale_mode, upscale_mode=upscale_mode, align_to=align_to,
        )
        stream_cfg = (eff_mode, target_size, eff_down, eff_up, (height, width))
        if self._stream_scale_config is not None and stream_cfg != self._stream_scale_config:
            raise ValueError('Scale or resolution configuration changed; call reset_stream() first')

        if eff_mode == "none":
            out = self.flow_estimation.forward_frame(frame, timestep=timestep)
            previous = self._previous_frame
            self._previous_frame = frame.detach().clone()
            self._stream_scale_config = stream_cfg
            if out is None:
                return None
            return self._synthesize_output(previous, frame, out)

        frame_lr = _resize_rgb(frame, target_size, eff_down)
        out_lr = self.flow_estimation.forward_frame(frame_lr, timestep=timestep)
        self._stream_scale_config = stream_cfg
        if eff_mode == "rgb":
            prev_lr = self._previous_lr_frame
            self._previous_lr_frame = frame_lr.detach().clone()
            self._previous_frame = frame.detach().clone()
            if out_lr is None:
                return None
            mid_lr = self._synthesize_output(prev_lr, frame_lr, out_lr)
            return _resize_rgb(mid_lr, (height, width), eff_up)

        prev_hr = self._previous_frame
        self._previous_frame = frame.detach().clone()
        if out_lr is None:
            return None
        out_hr = _upscale_flow(out_lr, target_size, (height, width), eff_up)
        out_hr = self._rescale_upscaled_flow(out_hr, target_size, (height, width))
        return self._synthesize_output(prev_hr, frame, out_hr)

    @torch.no_grad()
    def inference(self, video, timestep=0.5, **scale_kwargs):
        # Independent triplets must never inherit a different clip's cache.
        self.reset_stream()
        images = video.video_tensor
        self.forward_frame(images[:, 0], timestep=timestep, **scale_kwargs)
        return self.forward_frame(images[:, 2], timestep=timestep, **scale_kwargs)

    def train(self, mode=True):
        if mode:
            if hasattr(self, '_previous_frame'):
                self._previous_frame = None
            if hasattr(self, '_previous_lr_frame'):
                self._previous_lr_frame = None
            if hasattr(self, '_stream_scale_config'):
                self._stream_scale_config = None
        return super().train(mode)
