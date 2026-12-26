# RTL architecture

[← Project overview](../README.md) · [RTL simulation](../hardware/README.md)

## Accelerator

![FIACCEL RTL architecture](assets/fiaccel_rtl_top.svg)

The layout follows Figure 2(a) of the [FIACCEL paper](https://doi.org/10.1109/TCSII.2023.3329966),
redrawn against the current RTL. The three encoder stages feed
FMR; the previous encoded feature and the current feature are concatenated and
broadcast to four horizontal dilation branches. A 1×1 shrink layer feeds three
decoder stages. The three-channel HardTanh head produces horizontal motion,
vertical motion and a mask for host-side frame synthesis.

Selective transfer compares the upper three bits per encoded channel. Matching
signatures skip the write and retain the prior memory representative. The first
frame initializes history; subsequent frames produce midpoint outputs.

| Interface | Current RTL role |
|---|---|
| M00 | Input frames, descriptors and coefficient configuration |
| M01 | Encoded-feature reads and selective writes |
| M02 | Flow/mask output |

## Convolution core

![FIACCEL convolution core](assets/fiaccel_conv_core.svg)

The layout follows Figure 2(b): Loader → banked FM/WT buffers → Fetcher/holders
→ MACs → reduction → partial sums → scaling and activation → output buffer.
The current implementation reuses resident weights, sequences kernel columns,
uses decomposed transpose-convolution kernels to skip inserted zeros, and
implements quantization scales as shifts.

`Pn` and `Pr` describe input-channel and kernel-row axes; the kernel-column loop
corresponds to `Pc`. `Pm`, `Pe` and `Pf` describe output-channel and spatial axes.
The MAC glyphs and FM bank rows are schematic, with physical replication and
buffer capacities omitted.

## FPGA floorplan

![FIACCEL post-route floorplan on AMD Alveo U200](assets/fiaccel_u200_floorplan.png)

Post-route AMD Alveo U200 (`xcu200`, 300.0 MHz, Vivado/Vitis 2024.2) Device View
showing the routed accelerator placement across SLR0 and SLR1 alongside the U200
static shell.

## Protected RTL packaging

All 31 accelerator modules (encoder, FMR/selective transfer, HDC branches,
shrink, decoder, head, output/DMA logic, FM/WT buffers, MAC/reduction units,
and elastic/credit transport) are packaged into a single IEEE 1735-2014 V2
encrypted file ([`rtl_vp/FIACCEL.vp`](../rtl_vp/FIACCEL.vp)) with comments
removed and internal module names obfuscated for simulation-only XSim
evaluation.

These diagrams describe the current implementation using the paper's layout.
They do not assert that the U200-derived evaluation reproduces the published
U250 timing, resource usage or image quality.
