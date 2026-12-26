# FIACCEL

[![FIACCEL RTL architecture](docs/assets/fiaccel_rtl_top.svg)](docs/architecture.md)

**Memory Efficient Frame Interpolation Accelerator for Full-HD Video**<br>
Min Wu Jeong · Chae Eun Rhee | Inha University | IEEE TCAS-II, 2024

[Paper](https://doi.org/10.1109/TCSII.2023.3329966) · [Architecture](docs/architecture.md) · [RTL guide](hardware/README.md) · [U200 guide](hardware/u200/README.md) · [Weights](weights/u200_int8_abc/README.md) · [Bitstream](https://github.com/Miinuuu/FIACCEL/raw/refs/heads/main/hardware/u200/prebuilt/FIACCEL.xclbin)

> **Follow-up (4K):** For real-time **4K** multi-scale cross-attention video frame interpolation, see **[StreamVFI](https://github.com/Miinuuu/StreamVFI)** — running on Alveo U200 (300 MHz) at **34.60 fps** (**69.2 fps** 2× output) with **3.35 GB/s** DRAM bandwidth and **2.17 MiB** on-chip SRAM.

INT8 frame interpolation accelerator on **Alveo U200 (300 MHz)** using feature reuse, selective DRAM transfer, row-wise fusion, and kernel decomposition. Encrypted RTL is provided in [`rtl_vp/`](rtl_vp/) for XSim simulation.

## Demo

[![Animated preview: original and FPGA-interpolated video](media/demo_preview.gif)](media/fiaccel_u200_demo.mp4)

[Watch MP4](media/fiaccel_u200_demo.mp4)

| Input | Throughput |
|---|---:|
| 1080p | **90–180 fps** |

## Quickstart

### Run on Alveo U200

Requires Linux, idle Alveo U200 (`xilinx_u200_gen3x16_xdma_2_202110_1`), XRT, `g++` (C++17), Python 3, and FFmpeg.

```bash
source /opt/xilinx/xrt/setup.sh
make -C sw host
make check-public
python3 sw/video/interpolate_video.py input_1080p.mp4 output_1080p60.mp4 \
  --xclbin hardware/u200/prebuilt/FIACCEL.xclbin \
  --host build/u200/host --kernel-size 960x544
```

### Hardware emulation (`hw_emu`)

Requires Vivado/Vitis **2024.2** and XRT.

```bash
make -C sw host
mkdir -p build/hw_emu
cp hardware/u200/hw_emu/{FIACCEL.xclbin,emconfig.json,xrt.ini} build/hw_emu/
export XCL_EMULATION_MODE=hw_emu EMCONFIG_PATH="$PWD/build/hw_emu" XRT_INI_PATH="$EMCONFIG_PATH/xrt.ini"
FIACCEL_CONFIG_SMOKE=1 build/u200/host build/hw_emu/FIACCEL.xclbin
unset XCL_EMULATION_MODE EMCONFIG_PATH XRT_INI_PATH
```

### RTL simulation (XSim)

Requires Vivado **2024.2** and Python 3.

```bash
make sim        # 32-bit AXI
make sim-wide   # 256-bit AXI
make sim-waves  # waveforms
```

## Layout

| Path | Contents |
|---|---|
| `rtl_vp/` | Encrypted RTL modules |
| `hardware/` | XSim runner, U200 bitstream, and `hw_emu` image |
| `sw/` | XRT host and FFmpeg video pipeline |
| `weights/` | Quantized INT8 model weights |
| `media/`, `docs/` | Demo video/GIF and architecture docs |

<details>
<summary>Citation</summary>

```bibtex
@article{jeong2024fiaccel,
  title   = {FIACCEL: Memory Efficient Frame Interpolation Accelerator for Full-HD Video},
  author  = {Jeong, Min Wu and Rhee, Chae Eun},
  journal = {IEEE Transactions on Circuits and Systems II: Express Briefs},
  volume  = {71},
  number  = {4},
  pages   = {2289--2293},
  year    = {2024},
  doi     = {10.1109/TCSII.2023.3329966}
}
```

</details>
