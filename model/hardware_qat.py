"""RTL-compatible INT8 QAT with optional integer LUT-RMSNorm (B) and pixel-scale flow (A)."""
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .flow_estimation import _FeatureStream
from model.pipeline import FIACCELPipeline

NAMES = ("enc.0", "enc.2", "enc.4", "aspp1.0", "aspp2.0", "aspp3.0",
         "aspp4.0", "shrink.0", "dec.0", "dec.2", "dec.4", "output.0")
NORM_NAMES = ("enc_norm", "shrink_norm")


def build_inv_sqrt_lut():
    """256-entry 14-bit ROM LUT: LUT[idx] = round(65536 / sqrt(idx)) for idx in [64, 255]."""
    table = [8192] * 256
    for idx in range(64, 256):
        table[idx] = int(round(65536.0 / math.sqrt(float(idx))))
    return table


INV_SQRT_LUT = tuple(build_inv_sqrt_lut())


class _ReplaceForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, exact):
        return exact

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def integer_ste(value, operation="round"):
    exact = value.detach().round() if operation == "round" else value.detach().floor()
    return _ReplaceForward.apply(value, exact)


class HardwareRMSNorm(nn.Module):
    """Streaming per-pixel integer RMSNorm with 256-entry ROM LUT (zero div/sqrt/BRAM).

    Exact RTL integer forward (for unsigned UINT8 activations x_c in [0, 255] and
    power-of-two channel count C in {32, 64}):
        M = (sum_c(x_c^2) + C) >> log2(C)                in [1, 65026]
        e = floor(log2(M))                               in [0, 15]
        k = e >> 1                                       in [0, 7]
        idx = norm8(M, k)                                in [64, 255]
        y_c = clamp((x_c * gamma_c * LUT[idx]) >> (13 + k), 0, 255)
    where gamma_c = round(gamma * 256) in [0, 255].
    """

    def __init__(self, channels: int, init_gamma: float = 64.0):
        super().__init__()
        if channels <= 0 or (channels & (channels - 1)) != 0:
            raise ValueError(f"HardwareRMSNorm requires power-of-two channels; got {channels}")
        self.channels = int(channels)
        self.channel_shift = int(round(math.log2(channels)))
        # Stored in [0, 1] (scaled by 256) so AdamW step sizes match INT8 conv weights.
        init_val = max(0.0, min(255.0, float(init_gamma))) / 256.0
        self.gamma = nn.Parameter(torch.full((self.channels,), init_val, dtype=torch.float32))
        self.register_buffer("inv_sqrt_lut", torch.tensor(INV_SQRT_LUT, dtype=torch.int64))

    def integer_gamma(self):
        return integer_ste(self.gamma * 256.0).clamp(0.0, 255.0)

    def forward(self, x):
        gamma_q = self.integer_gamma().view(1, -1, 1, 1)
        # Smooth differentiable STE surrogate matching exact integer formula.
        rms = torch.sqrt((x * x).mean(dim=1, keepdim=True) + 1.0)
        surrogate = ((x / rms) * gamma_q).clamp(0.0, 255.0)
        with torch.no_grad():
            x_int = x.detach().round().clamp(0, 255).to(torch.int64)
            sq_sum = (x_int * x_int).sum(dim=1, keepdim=True) + self.channels
            m = sq_sum >> self.channel_shift
            # float64 has 53-bit mantissa, so floor(log2(m)) is exact for all m in [1, 65535].
            e = torch.floor(torch.log2(m.to(torch.float64))).to(torch.int64).clamp(0, 15)
            k = e >> 1
            shift_amt = 2 * k - 6
            idx = torch.where(
                shift_amt >= 0,
                m >> shift_amt.clamp(min=0),
                m << (-shift_amt).clamp(min=0),
            ).clamp(64, 255)
            lut_val = self.inv_sqrt_lut[idx]
            g_int = gamma_q.detach().to(torch.int64)
            shift = 13 + k
            exact = (((x_int * g_int * lut_val) + (1 << (shift - 1))) >> shift).clamp(0, 255).to(x.dtype)
        return _ReplaceForward.apply(surrogate, exact)


class _HardwareLayer:
    def _init_hardware(self, shift, head, signed_input, use_bias=False):
        self.register_buffer("right_shift", torch.tensor(shift, dtype=torch.long))
        self.head, self.signed_input = head, signed_input
        self.use_bias = bool(use_bias)
        # Six-bit shift is a fixed deployment parameter, not a trainable scale.
        self.shift = int(shift)
        # Worst-case INT8*input partial sum bound (+32768 if INT16 bias enabled); if < 2**24, FP32 is unconditionally exact.
        in_axis = 0 if self.transposed else 1
        max_taps = int(self.weight.shape[in_axis] * self.weight.shape[2] * self.weight.shape[3])
        self._input_max = 128 if signed_input else 255
        self._bias_max = 32768 if self.use_bias else 0
        self._static_fp32_safe = (max_taps * 128 * self._input_max + self._bias_max) < (1 << 24)
        self._bound_cache_key = None
        self._bound_cache_dtype = torch.float32

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self.shift = int(self.right_shift.item())
        self._bound_cache_key = None

    def integer_weight(self):
        return integer_ste(self.weight * (2 ** self.shift)).clamp(-128, 127)

    def integer_bias(self):
        if not self.use_bias or self.bias is None:
            return None
        return integer_ste(self.bias * (2 ** self.shift)).clamp(-32768, 32767)

    def _cache_key(self):
        return (id(self.weight), self.weight._version, self.shift)

    def _max_row_l1(self, weight):
        rows = weight.transpose(0, 1) if self.transposed else weight
        return rows.detach().abs().flatten(1).sum(1).max()

    def _exact_dtype(self, weight):
        if self._static_fp32_safe:
            return torch.float32
        key = self._cache_key()
        if self._bound_cache_key != key:
            bound = self._max_row_l1(weight).item() * self._input_max + self._bias_max
            self._bound_cache_dtype = torch.float32 if bound < (1 << 24) else torch.float64
            self._bound_cache_key = key
        return self._bound_cache_dtype

    def forward(self, x):
        weight = self.integer_weight()
        int_bias = self.integer_bias()
        # Bound every partial integer sum, not only the final accumulator.
        # FP32 is exact within 2**24 with TF32 disabled; use FP64 otherwise.
        dtype = self._exact_dtype(weight)
        b_cast = int_bias.to(dtype) if int_bias is not None else None
        if self.transposed:
            accumulator = F.conv_transpose2d(x.to(dtype), weight.to(dtype), bias=b_cast, stride=self.stride,
                padding=self.padding, output_padding=self.output_padding, dilation=self.dilation)
        else:
            accumulator = F.conv2d(x.to(dtype), weight.to(dtype), bias=b_cast, stride=self.stride,
                                   padding=self.padding, dilation=self.dilation)
        preactivation = accumulator / (2 ** self.shift)
        codes = integer_ste(preactivation, "floor")
        return codes.clamp(-16384, 16384).float() if self.head else codes.clamp(0, 255).float()


class HardwareConv(_HardwareLayer, nn.Conv2d):
    def __init__(self, ci, co, k=3, stride=1, dilation=1, shift=8, head=False, signed_input=False, use_bias=False):
        super().__init__(ci, co, k, stride=stride, padding=(0, 0) if k == 1 else (1, dilation),
                         dilation=(1, dilation), bias=bool(use_bias))
        if use_bias:
            nn.init.zeros_(self.bias)
        self._init_hardware(shift, head, signed_input, use_bias=use_bias)


class HardwareTranspose(_HardwareLayer, nn.ConvTranspose2d):
    def __init__(self, ci, co, shift=8, use_bias=False):
        super().__init__(ci, co, 3, stride=2, padding=1, output_padding=1, bias=bool(use_bias))
        if use_bias:
            nn.init.zeros_(self.bias)
        self._init_hardware(shift, False, False, use_bias=use_bias)


class HardwareFlow(_FeatureStream):
    def __init__(
        self,
        initial_mapping=None,
        initial_state=None,
        selective_transfer=True,
        fmr_noise_prob=0.0,
        use_rmsnorm=False,
        norm_init_gamma=64.0,
        use_bias=False,
    ):
        super().__init__()
        if not 0.0 <= float(fmr_noise_prob) <= 1.0:
            raise ValueError(f"fmr_noise_prob must be in [0, 1]; got {fmr_noise_prob}")
        self.fmr_noise_prob = float(fmr_noise_prob)
        mapping_doc = json.loads(Path(initial_mapping).read_text()) if initial_mapping else None
        if use_rmsnorm is None:
            use_rmsnorm = bool(mapping_doc and mapping_doc.get("norm_layers"))
        if use_bias is None:
            use_bias = bool(
                mapping_doc and any("bias" in mapping_doc["layers"].get(n, {}) for n in NAMES)
            )
        self.use_rmsnorm = bool(use_rmsnorm)
        self.use_bias = bool(use_bias)
        # The integer-sum certificate requires full FP32 multiplication.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        # Direct GEMM/col2im preserves integer sums. FFT/Winograd transforms
        # can introduce fractions even when the input and weights are integers.
        torch.backends.cudnn.enabled = False
        torch.backends.mkldnn.enabled = False
        self._init_stream(1.0, selective_transfer)
        ub = self.use_bias
        self.enc = nn.Sequential(HardwareConv(3, 8, stride=2, signed_input=True, use_bias=ub), nn.Identity(),
                                 HardwareConv(8, 16, stride=2, use_bias=ub), nn.Identity(),
                                 HardwareConv(16, 32, stride=2, use_bias=ub), nn.Identity())
        for i in range(1, 5):
            setattr(self, f"aspp{i}", nn.Sequential(HardwareConv(64, 64, dilation=i, use_bias=ub), nn.Identity()))
        self.shrink = nn.Sequential(HardwareConv(256, 64, k=1, use_bias=ub), nn.Identity())
        self.dec = nn.Sequential(HardwareTranspose(64, 32, use_bias=ub), nn.Identity(),
                                 HardwareTranspose(32, 16, use_bias=ub), nn.Identity(),
                                 HardwareTranspose(16, 8, use_bias=ub), nn.Identity())
        self.output = nn.Sequential(HardwareConv(8, 3, head=True, use_bias=ub), nn.Identity())
        if self.use_rmsnorm:
            self.enc_norm = HardwareRMSNorm(32, init_gamma=norm_init_gamma)
            self.shrink_norm = HardwareRMSNorm(64, init_gamma=norm_init_gamma)
        if mapping_doc is not None:
            self.load_mapping(mapping_doc)
        if initial_state:
            state = torch.load(initial_state, map_location="cpu", weights_only=True)
            # Allow warm-starting use_rmsnorm/use_bias models from plain initial_state.pt.
            missing, unexpected = self.load_state_dict(state, strict=False)
            allowed_missing = {
                "enc_norm.gamma", "enc_norm.inv_sqrt_lut",
                "shrink_norm.gamma", "shrink_norm.inv_sqrt_lut",
            } | {f"{n}.bias" for n in NAMES}
            if unexpected or (set(missing) - allowed_missing):
                raise RuntimeError(
                    f"Incompatible initial_state keys: missing={missing}, unexpected={unexpected}"
                )
        self._checked_layers = tuple(
            layer for layer in (self.get_submodule(n) for n in NAMES)
            if not layer._static_fp32_safe
        )

    @torch.no_grad()
    def _refresh_exact_dtypes(self):
        stale = [layer for layer in self._checked_layers if layer._bound_cache_key != layer._cache_key()]
        if not stale:
            return
        # Combine all non-static layer bounds into one single device-to-host sync per optimizer step.
        bounds = torch.stack([
            layer._max_row_l1(layer.integer_weight()) * layer._input_max + layer._bias_max
            for layer in stale
        ])
        if bounds.max().item() < (1 << 24):
            for layer in stale:
                layer._bound_cache_dtype = torch.float32
                layer._bound_cache_key = layer._cache_key()
        else:
            for layer, val in zip(stale, bounds.tolist()):
                layer._bound_cache_dtype = torch.float32 if val < (1 << 24) else torch.float64
                layer._bound_cache_key = layer._cache_key()

    @torch.no_grad()
    def load_mapping(self, document):
        for name in NAMES:
            layer, data = self.get_submodule(name), document["layers"][name]
            if list(layer.weight.shape) != data["shape"]:
                raise ValueError(f"{name}: incompatible weight shape")
            shift = data["shift"]
            if type(shift) is not int or not 0 <= shift <= 63:
                raise ValueError(f"{name}: invalid shift")
            weight = torch.tensor(data["values"], dtype=torch.float32).reshape(data["shape"])
            if not torch.isfinite(weight).all() or (weight < -128).any() or (weight > 127).any() or not torch.equal(weight, weight.round()):
                raise ValueError(f"{name}: expected signed INT8 weights")
            layer.weight.copy_(weight / (2 ** shift))
            layer.right_shift.fill_(shift)
            layer.shift = shift
            if self.use_bias and layer.bias is not None:
                if "bias" in data:
                    bvals = data["bias"]
                    if len(bvals) != layer.bias.numel() or any(type(v) is not int or not -32768 <= v <= 32767 for v in bvals):
                        raise ValueError(f"{name}: expected {layer.bias.numel()} signed INT16 bias values")
                    layer.bias.copy_(torch.tensor(bvals, dtype=torch.float32) / (2 ** shift))
                else:
                    layer.bias.zero_()
        norm_layers = document.get("norm_layers")
        if norm_layers and self.use_rmsnorm:
            for norm_name in NORM_NAMES:
                if norm_name in norm_layers:
                    norm_mod = self.get_submodule(norm_name)
                    vals = norm_layers[norm_name]["values"]
                    if len(vals) != norm_mod.channels or any(type(v) is not int or not 0 <= v <= 255 for v in vals):
                        raise ValueError(f"{norm_name}: expected {norm_mod.channels} uint8 gamma values")
                    norm_mod.gamma.copy_(torch.tensor(vals, dtype=torch.float32) / 256.0)

    @staticmethod
    def input_codes(image):
        return integer_ste(image * 255).clamp(0, 255) - 128

    def _encode(self, image):
        feat = self.enc(self.input_codes(image))
        return self.enc_norm(feat) if self.use_rmsnorm else feat

    def bottleneck(self, joined):
        feat = self.shrink(torch.cat([getattr(self, f"aspp{i}")(joined) for i in range(1, 5)], 1))
        return self.shrink_norm(feat) if self.use_rmsnorm else feat

    def _decode(self, previous, current):
        return self.output(self.dec(self.bottleneck(torch.cat((previous, current), 1)))) / 16384

    def forward(self, previous, current, timestep=0.5):
        if timestep != 0.5:
            raise ValueError("Only midpoint interpolation is supported")
        self._refresh_exact_dtypes()
        encoded = self._encode(torch.cat((previous, current), 0))
        a, b = encoded.split(previous.shape[0], 0)
        if self.training and self.fmr_noise_prob > 0.0:
            mask = torch.rand((a.shape[0], 1, a.shape[2], a.shape[3]), device=a.device) < self.fmr_noise_prob
            if mask.any():
                with torch.no_grad():
                    bucket = torch.floor(a / 32.0) * 32.0
                    rand_low = torch.randint(0, 32, a.shape, device=a.device, dtype=a.dtype)
                    drifted = (bucket + rand_low).clamp(0.0, 255.0)
                    a_noisy = torch.where(mask, drifted, a)
                a = a + (a_noisy - a).detach()
        return self._decode(a, b)

    @torch.no_grad()
    def export_document(self, pixel_flow_scale: int = 0):
        if self.training:
            raise RuntimeError("Export requires model.eval()")
        layers_doc = {}
        for name in NAMES:
            mod = self.get_submodule(name)
            if not torch.isfinite(mod.integer_weight()).all():
                raise ValueError(f"{name}: nonfinite weights")
            entry = dict(
                shape=list(mod.weight.shape),
                values=mod.integer_weight().to(torch.int8).cpu().flatten().tolist(),
                shift=mod.shift,
            )
            if self.use_bias and mod.bias is not None:
                ib = mod.integer_bias()
                if not torch.isfinite(ib).all():
                    raise ValueError(f"{name}: nonfinite bias")
                entry["bias"] = ib.to(torch.int16).cpu().flatten().tolist()
            layers_doc[name] = entry
        doc = dict(depths=[8, 16, 32, 64, 32, 16, 8], output_channels=3, layers=layers_doc)
        if self.use_rmsnorm:
            doc["norm_layers"] = {
                norm_name: dict(
                    channels=self.get_submodule(norm_name).channels,
                    values=self.get_submodule(norm_name).integer_gamma().to(torch.uint8).cpu().flatten().tolist(),
                )
                for norm_name in NORM_NAMES
            }
        if int(pixel_flow_scale) > 0:
            doc["pixel_flow_scale"] = int(pixel_flow_scale)
        return doc


def integer_synthesis(previous, current, flow, flow_scale: int = 0):
    """Exact RGB integer forward path; all inputs here are integer tensors.

    When ``flow_scale > 0`` (e.g. 255 for pixel-fixed-scale mode A), flow_x and flow_y
    are scaled by ``flow_scale`` regardless of resolution instead of ``(w-1, h-1)``.
    """
    n, c, h, w = previous.shape
    x = torch.arange(w, device=flow.device).reshape(1, 1, w) * 256
    y = torch.arange(h, device=flow.device).reshape(1, h, 1) * 256
    scale_x = int(flow_scale) if int(flow_scale) > 0 else (w - 1)
    scale_y = int(flow_scale) if int(flow_scale) > 0 else (h - 1)
    sx, sy = (flow[:, 0] * scale_x) >> 8, (flow[:, 1] * scale_y) >> 8

    def sample(rgb, xx, yy):
        xx, yy = xx.clamp(0, (w-1)*256), yy.clamp(0, (h-1)*256)
        x0, y0, xf, yf = xx >> 8, yy >> 8, xx & 255, yy & 255
        x1, y1 = (x0+1).clamp(max=w-1), (y0+1).clamp(max=h-1)
        pixels = rgb.reshape(n, c, h*w)

        def gather(a, b):
            return pixels.gather(2, (b*w+a).reshape(n, 1, h*w).expand(n, c, h*w)).reshape(n, c, h, w)
        return (gather(x0, y0)*((256-xf)*(256-yf)).unsqueeze(1) +
                gather(x1, y0)*(xf*(256-yf)).unsqueeze(1) +
                gather(x0, y1)*((256-xf)*yf).unsqueeze(1) +
                gather(x1, y1)*(xf*yf).unsqueeze(1))
    a, b = sample(previous, x-sx, y-sy), sample(current, x+sx, y+sy)
    alpha = (16384+flow[:, 2]).unsqueeze(1)
    return ((a*alpha+b*(32768-alpha)+(1 << 30)) >> 31).clamp(0, 255)


class HardwarePipeline(FIACCELPipeline):
    def __init__(self, flow_estimation, *args, pixel_flow_scale: int = 0, **kwargs):
        super().__init__(flow_estimation, *args, **kwargs)
        if int(pixel_flow_scale) < 0:
            raise ValueError(f"pixel_flow_scale must be non-negative; got {pixel_flow_scale}")
        self.pixel_flow_scale = int(pixel_flow_scale)

    @staticmethod
    def synthesize(previous, current, out, flow_scale: int = 0):
        h, w = previous.shape[-2:]
        out = out[:, :, :h, :w]
        scale_x = int(flow_scale) if int(flow_scale) > 0 else max(w - 1, 1)
        scale_y = int(flow_scale) if int(flow_scale) > 0 else max(h - 1, 1)
        # Use snapped Q8 coordinates in the differentiable bilinear surrogate.
        dx = integer_ste(out[:, 0] * scale_x * 64, "floor")
        dy = integer_ste(out[:, 1] * scale_y * 64, "floor")
        snapped = torch.stack((dx / (64 * max(w - 1, 1)), dy / (64 * max(h - 1, 1)), out[:, 2]), 1)
        surrogate = FIACCELPipeline.synthesize(previous, current, snapped)
        with torch.no_grad():
            a = (previous*255).round().clamp(0, 255).long()
            b = (current*255).round().clamp(0, 255).long()
            flow = (out*16384).round().clamp(-16384, 16384).long()
            exact = integer_synthesis(a, b, flow, flow_scale=flow_scale).float()/255
        return _ReplaceForward.apply(surrogate, exact)

    def _synthesize_output(self, previous, current, out):
        return self.synthesize(previous, current, out, flow_scale=self.pixel_flow_scale)

    def _rescale_upscaled_flow(self, out_hr, lr_size, hr_size):
        if self.pixel_flow_scale <= 0 or lr_size == hr_size:
            return out_hr
        ih, iw = lr_size
        hh, hw = hr_size
        rx = float(max(hw - 1, 1)) / float(max(iw - 1, 1))
        ry = float(max(hh - 1, 1)) / float(max(ih - 1, 1))
        return torch.stack(
            ((out_hr[:, 0] * rx).clamp(-1.0, 1.0), (out_hr[:, 1] * ry).clamp(-1.0, 1.0), out_hr[:, 2]),
            dim=1,
        )
