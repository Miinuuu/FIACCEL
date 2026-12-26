# Trained U200 INT8 A+B+C Model

Full production channels (**8 → 16 → 32 → 64 → 32 → 16 → 8**) with
generalization enhancements:

- **Pixel-scale flow mode** (`--pixel-flow`, `pixel_flow_scale = 255`): resolution-invariant physical pixel scaling across arbitrary input resolutions and aspect ratios.
- **Integer RMSNorm** (`enc_norm` 32 ch, `shrink_norm` 64 ch; 96 UINT8 `gamma` parameters): integer inverse-sqrt normalization for illumination/contrast robustness.
- **Per-channel signed INT16 bias** (435 parameters across all 12 conv/deconv layers).

Trained for 30 epochs (17,160 steps) with bit-exact integer QAT on Vimeo-90K and scene-disjoint multi-stride/multi-scale X4K1000FPS.

| Benchmark | Legacy Baseline | A+B+C (`u200_int8_abc`) | Delta |
|---|---:|---:|---:|
| Vimeo-90K Test `256×256` (3,782) | 30.710 dB | **31.151 dB** | **+0.440 dB** |
| Vimeo-90K Test `448×256` native (3,782) | 27.823 dB | **31.703 dB** | **+3.880 dB** |
| Unseen X4K 12 scenes `768×768` s8 native | 22.095 dB | **25.982 dB** | **+3.887 dB** |
| Official 4K `XTest` s8 `flow 960×544` | 21.872 dB | **27.938 dB** | **+6.066 dB** |
| 1080p CGI (`bbb_source.mp4`) `flow 960×544` | 36.327 dB | **44.941 dB** | **+8.614 dB** |

| File | Use |
|---|---|
| `config.hex` | Packed configuration records consumed by the XRT host |
| `quantized_model.json` | Integer weights, INT16 biases, RMSNorm gammas, shifts, and `pixel_flow_scale` |
| `manifest.json` | Layer layout and export provenance |
