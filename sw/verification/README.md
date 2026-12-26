# Weight packing and host verification

Run commands from the repository root.

## Integer document to hardware records

```bash
python3 sw/verification/export_weights.py \
  --input weights/u200_int8_abc/quantized_model.json --output build/weights
```

This conversion uses Python's standard library to pack an integer weight
document into the 48-bit `config.hex` records consumed by the U200 XRT host.
The published `weights/u200_int8_abc/config.hex` is ready for board inference
without re-exporting.

## Host and deployment checks (CPU only)

```bash
make -C sw test
```

This runs the C++ host scheduling / frame I/O / bilinear resize tests
(`sw/verification/test_host_pipeline.py`) and the deployment bundle integrity
checks (`sw/verification/test_u200_model.py`) without requiring an FPGA board.
