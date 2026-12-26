# FIACCEL

[![FIACCEL RTL architecture](docs/assets/fiaccel_rtl_top.svg)](docs/architecture.md)

**Memory Efficient Frame Interpolation Accelerator for Full-HD Video**<br>
Min Wu Jeong · Chae Eun Rhee | Inha University | IEEE TCAS-II, 2024

[Paper](https://doi.org/10.1109/TCSII.2023.3329966) · [Architecture](docs/architecture.md) · [RTL guide](hardware/README.md) · [U200 guide](hardware/u200/README.md) · [Weights](weights/u200_int8/README.md) · [Bitstream](https://github.com/Miinuuu/FIACCEL/raw/refs/heads/main/hardware/u200/prebuilt/FIACCEL.xclbin)

> **Follow-up (4K):** For real-time **4K** multi-scale cross-attention video frame interpolation, see **[StreamVFI](https://github.com/Miinuuu/StreamVFI)** — running on Alveo U200 (300 MHz) at **34.2 fps** (**68.4 fps** 2× output) with **3.34 GB/s** DRAM bandwidth and **0.97 MiB (996.8 KiB)** on-chip SRAM.

INT8 frame interpolation accelerator on **Alveo U200 (300 MHz)** using feature reuse, selective DRAM transfer, row-wise fusion, and kernel decomposition. Encrypted RTL is provided in [`rtl_vp/`](rtl_vp/) for XSim simulation.

## Demo

[![Animated preview: original and FPGA-interpolated video](media/demo_preview.gif)](media/fiaccel_u200_demo.mp4)

[Watch MP4](media/fiaccel_u200_demo.mp4)

| Input | Throughput |
|---|---:|
| 1080p | **90–180 fps** |

## FPGA Floorplan

[![FIACCEL post-route floorplan on AMD Alveo U200](docs/assets/fiaccel_u200_floorplan.png)](docs/assets/fiaccel_u200_floorplan.png)

Post-route AMD Alveo U200 (`xcu200`, 300.0 MHz) Device View: **SLR0** hosts the 3-stage encoder, feature memory reuse (FMR), four horizontal dilation branches, 1×1 shrink layer, and DMA/output logic, while **SLR1** hosts the 3-stage decoder, HardTanh flow/mask head, and the U200 platform shell (**SLR2** remains unused headroom).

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
| `hardware/` | XSim runner and U200 bitstream |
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
