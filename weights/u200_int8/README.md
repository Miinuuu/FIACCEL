# Trained U200 INT8 Model

Full production channels (**8 → 16 → 32 → 64 → 32 → 16 → 8**) with
bit-exact hardware quantization:

- **Pixel-scale flow mode** (`--pixel-flow`, `pixel_flow_scale = 255`): resolution-invariant physical pixel scaling across arbitrary input resolutions and aspect ratios.
- **Integer RMSNorm** (`enc_norm` 32 ch, `shrink_norm` 64 ch; 96 UINT8 `gamma` parameters): integer inverse-sqrt normalization for illumination/contrast robustness.
- **Per-channel signed INT16 bias** (435 parameters across all 12 conv/deconv layers).

Trained with two-stage curriculum training (float pretraining followed by bit-exact integer QAT with EMA) on Vimeo-90K and X4K1000FPS.

| Benchmark | INT8 (`u200_int8`) |
|---|---:|
| Vimeo-90K Test `448×256` (3,782) | **32.51 dB** (SSIM 0.956) |
| UCF101 (379) | **34.65 dB** (SSIM 0.965) |
| Xiph-2K (392) | **33.47 dB** (SSIM 0.914) |
| Xiph-4K `2048×1080` crop (392) | **31.60 dB** (SSIM 0.866) |
| Xiph-UHD `3840×2160` (`flow 1024×544`) | **32.61 dB** |
| Middlebury IE (12) | **2.84** |
| SNU-FILM Easy / Med / Hard / Ext | **38.42 / 33.75 / 28.26 / 23.41 dB** |
| Official 4K `XTest` t=32 UHD (`flow 1024×544`) | **23.79 dB** |

| File | Use |
|---|---|
| `config.hex` | Packed 48-bit configuration records consumed by the XRT host |
| `quantized_model.json` | Integer weights, INT16 biases, RMSNorm gammas, shifts, and `pixel_flow_scale` |
| `manifest.json` | Layer layout and quantization metadata |
