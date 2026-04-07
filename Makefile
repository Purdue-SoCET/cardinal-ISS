PYTHON := python3
EMULATOR := src/emulator.py

# need to bring .hex or .bin file from the compiler
# use run-kernel ... to simulate

# Default Parameters (Overridden by the generic test script)
THREADS ?= 32
BLOCKS ?= 1
START_PC ?= 0
INPUT ?= meminit.hex
FORMAT ?= bin
COUNT ?= 0

# The Interface
run-%:
	$(PYTHON) $(EMULATOR) -t $(THREADS) -b $(BLOCKS) --start-pc $(START_PC) --mem-format $(FORMAT) $(if $(filter-out 0,$(COUNT)),--count $(COUNT),) tests/complex_tests/$*/$*.$(if $(filter hex,$(FORMAT)),hex,bin)

clean:
	rm -f *.out *.log *.hex