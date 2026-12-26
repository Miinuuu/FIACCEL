# U200 board demo

[Project overview](../../README.md) · [Demo MP4](../../media/fiaccel_u200_demo.mp4) · [XSim evaluation](../README.md)

**Board build image:** [Download FIACCEL.xclbin](https://github.com/Miinuuu/FIACCEL/raw/refs/heads/main/hardware/u200/prebuilt/FIACCEL.xclbin)
— 60.5 MB (57.7 MiB), U200 / 300.0 MHz, AXI-Lite runtime resolution (`0x48`/`0x4c`). [Image manifest](prebuilt/manifest.json).

<img src="../../docs/assets/alveo_u200.jpeg" width="640" alt="Alveo U200 installed in the server">

Alveo U200 installed in the server.

## Validated on hardware

| Item | Result |
|---|---|
| Tools / platform | Vivado and Vitis 2024.2 / `xilinx_u200_gen3x16_xdma_2_202110_1` |
| Kernel clock | 300.0 MHz |
| Runtime resolution | AXI-Lite `0x48` (`width`, 16..1920 step 8) and `0x4c` (`height`, 8..1080 step 8) on a single bitstream |
| Model | 10-epoch trained INT8 weights; 12 shift scales |
| Exact reference check | 3 input frames → 6 output frames at `1920×1080`; all 37,324,800 RGB bytes match (`0` diff) + 2-frame golden check (`4,147,200` RGB px, `0` diff) |
| MP4 pipeline | 1920×1080, 90 fps / 180 frames → 180 fps / 360 frames (**99.1 pairs/s**, **199.4 out fps**, `max_kernel_cycles = 2,964,338`, `0` over budget) |

The reference check models selective transfer with persistent feature
representatives. The video pipeline runs FFmpeg decode → XRT host → U200
→ FFmpeg encode. Output order is original A → midpoint A/B → original B;
the final original is repeated once to preserve duration.
FPS above describes the encoded video. [Validation summary](validation.json).

## Build the host and run a video

Requires Linux, a C++17 compiler, XRT development headers/libraries,
FFmpeg/FFprobe and the U200 platform listed above.
Use an idle U200 and run from the repository root:

```bash
make -C sw host
python3 hardware/scripts/check_public.py
python3 sw/video/interpolate_video.py input_1080p.mp4 output_1080p180.mp4 \
  --xclbin hardware/u200/prebuilt/FIACCEL.xclbin \
  --host build/u200/host --weights weights/u200_int8/config.hex
```

Frames pass through bounded pipes. Three input BOs and two output BOs are
allocated once and reused: the next input upload and previous output readback
overlap the current FPGA command. Kernel commands remain ordered to preserve
selective-transfer history. Host frame storage is also reused; memory use is
independent of video length. The command writes frame counts and execution
metadata beside the output video. The default fixed-pattern host self-test
loads synthetic coefficients; the video command above loads the published
trained weights.

`HOST_PROFILE` reports measured stream time, while `VIDEO_SUMMARY` reports
frame counts. Add `--serial` to the host's `--video-stream` command to compare
with serial scheduling. CPU checks require no board: `make -C sw test`.

## Hardware build configuration

The completed development build used three 32-bit AXI masters, bursts up to
256 beats and up to eight outstanding requests. [`link.cfg`](link.cfg) maps
M00/M02 to DDR0 and M01 to DDR1, requests 300 MHz, and selects SLR balancing,
congestion-aware placement and physical optimization. Vitis frequency scaling
was enabled; the completed design retained 300 MHz.

For a development environment with an independently supplied FIACCEL kernel XO:

```bash
mkdir -p build/u200
v++ -t hw \
  --platform xilinx_u200_gen3x16_xdma_2_202110_1 \
  --config hardware/u200/link.cfg \
  -l /path/to/FIACCEL.xo -o build/u200/FIACCEL.xclbin
```

The encrypted RTL in this repository permits XSim evaluation and signal
inspection. It does not permit synthesis or bitstream generation. The command
above requires a separately authorized kernel XO. The prebuilt xclbin is
provided for board execution; it does not change the protected RTL permissions.
