# Shared cocotb Makefile fragment. `asp regress` runs it per testbench as
#   make -f <package>/flow/data/cocotb.mk ASP_TOP=<module> ASP_TEST_MODULE=test_<module> \
#        ASP_SOURCES="<all hw/rtl/*.sv>" ASP_INCDIRS="<gen dir>" \
#        SIM_BUILD=<build/<point>/sim/<module>> COCOTB_RESULTS_FILE=<.../results.xml>
# It is referenced by path, never copied into a study. Every source is passed and
# Verilator elaborates only ASP_TOP (--top-module), so a testbench for a child module and
# one for the top use the same list.
SIM ?= verilator
TOPLEVEL_LANG ?= verilog

VERILOG_SOURCES = $(ASP_SOURCES)
COCOTB_TOPLEVEL = $(ASP_TOP)
COCOTB_TEST_MODULES = $(ASP_TEST_MODULE)

ifeq ($(SIM),verilator)
EXTRA_ARGS += $(addprefix +incdir+,$(ASP_INCDIRS))
# Contract rule S11: Verilator -Wall clean. A lint_off in the source needs a comment why.
EXTRA_ARGS += -Wall --assert
# Verilator configuration files (.vlt): the waivers for vendored library cells, scoped to
# their files (agentsparse.harness.lib.verilator_config); empty for a design without them.
EXTRA_ARGS += $(ASP_VERILATOR_CONFIG)
# Random initial state. Verilator otherwise starts every register and memory at zero and
# turns every 'x into zero, so a missing reset or a read of a never-written memory word
# simulates as if it were correct. Compiled with unique X values, run with them
# randomised from ASP_RAND_SEED (the runner passes ASP_SEED, default 1): a failure is
# reproduced by rerunning with the same ASP_SEED. ASP_X_INIT=zero restores the two-state
# zero start (only for demonstrating what that hides; never for a regression).
ASP_RAND_SEED ?= 1
ASP_X_INIT ?= random
ifeq ($(ASP_X_INIT),random)
EXTRA_ARGS += --x-initial unique --x-assign unique
COCOTB_PLUSARGS += +verilator+rand+reset+2 +verilator+seed+$(ASP_RAND_SEED)
else
EXTRA_ARGS += --x-initial fast --x-assign fast
endif
ifdef WAVES
EXTRA_ARGS += --trace-fst --trace-structs
endif
# asp sim --trace-on-fail: a VCD of the run (asp trace reads it), in its own build
ifdef ASP_TRACE_FILE
COMPILE_ARGS += --trace --trace-structs
SIM_ARGS += --trace --trace-flush --trace-file $(ASP_TRACE_FILE)
endif
# asp regress --coverage: Verilator's line, toggle and cover-statement coverage, written by
# the simulation to ASP_COVERAGE_FILE (read with verilator_coverage, verify/coverage.py)
ifdef ASP_COVERAGE_FILE
EXTRA_ARGS += --coverage-line --coverage-toggle --coverage-user
COCOTB_PLUSARGS += +verilator+coverage+file+$(ASP_COVERAGE_FILE)
endif
else
COMPILE_ARGS += $(addprefix -I,$(ASP_INCDIRS))
endif

# A test filter is a regular expression (c11_|c12_). cocotb's makefile pastes it into the
# simulation's shell command unquoted, where | ( ) ; and spaces break the run ("bash:
# c12_: command not found", no results.xml): quoted here, read raw so
# a $ anchor is not taken for a make variable.
ifneq ($(strip $(value COCOTB_TEST_FILTER)),)
override COCOTB_TEST_FILTER := '$(subst ','"'"',$(value COCOTB_TEST_FILTER))'
endif

include $(shell cocotb-config --makefiles)/Makefile.sim
