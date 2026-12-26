PYTHON ?= python3
.DEFAULT_GOAL := help

.PHONY: help check-public host test sim sim-wide sim-waves
help:
	@echo "check-public  Verify protected RTL and approved images"
	@echo "host          Build the U200 XRT host"
	@echo "test          Run host and deployment tests (CPU only)"
	@echo "sim           Run the encrypted 32-bit AXI XSim fixture"
	@echo "sim-wide      Run the 256-bit AXI XSim fixture"
	@echo "sim-waves     Run XSim with debug signals and waveforms"

check-public:
	$(PYTHON) hardware/scripts/check_public.py
host:
	$(MAKE) -C sw host
test: check-public
	$(MAKE) -C sw test PYTHON=$(PYTHON)
sim: check-public
	$(PYTHON) hardware/sim/run_xsim.py
sim-wide: check-public
	$(PYTHON) hardware/sim/run_xsim.py --data-width 256 --output build/public_xsim_256
sim-waves: check-public
	$(PYTHON) hardware/sim/run_xsim.py --waves --output build/public_xsim_waves
