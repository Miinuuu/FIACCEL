# Protected RTL Package

[`FIACCEL.vp`](FIACCEL.vp) packages the full accelerator RTL (including the `FIACCEL` top module) as a single encrypted IEEE 1735-2014 V2 (`Vivado 2024.2`, `AES128-CBC`) file with **simulation-only** rights. Comments are stripped and internal module names are obfuscated.

[`files.f`](files.f) lists the encrypted source relative to the repository root, and [`manifest.json`](manifest.json) records package metadata.

Synthesis, probing, schematic visibility, modification, netlist export, configuration visibility, and bitstream generation are disabled. Run `make sim` from the repository root (see the [simulation guide](../hardware/README.md)).
