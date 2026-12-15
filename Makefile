# Makefile (R1, R3, R4, R5: + test_repeat; V4 integration: gemv_v4.o in libgemv.a). Flags = results/env/raw/compile_flags.txt exactly, plus -Isrc.
NVCC    ?= nvcc
FLAGS   := $(shell cat results/env/raw/compile_flags.txt)
NVFLAGS := $(FLAGS) -Isrc
BUILD   := build
SASSDIR := results/sass

V3_TUS   := mxfp4_acc32 mxint4_acc32 int4g32_acc32 int4g128_acc32 mxfp4_x4 mxint4_x4 int4g32_x4 int4g128_x4
LIB_OBJS := $(BUILD)/gemv_v0.o $(BUILD)/gemv_v1.o $(BUILD)/gemv_registry.o \
            $(BUILD)/gemv_v1late.o $(BUILD)/gemv_v2_mxfp4.o $(BUILD)/gemv_v2_mxint4.o $(BUILD)/gemv_v2_int4.o \
            $(patsubst %,$(BUILD)/gemv_v3_%.o,$(V3_TUS)) $(BUILD)/gemv_v4.o
# R4: all ptxas logs go to PTXLOG (default results/sass/r4; T6 final build: make PTXLOG=results/sass/r4/final);
# the R1 (results/sass/) and R3 (results/sass/r3/) logs stay untouched.
PTXLOG   ?= $(SASSDIR)/r4
SASS3    := $(PTXLOG)
HDRS     := src/gemv_api.h src/gemv_common.cuh src/decode_plain.cuh src/gemv_kernels.h src/decode_repacked.cuh src/gemv_v2_kernel.cuh \
            src/gemv_v3_kernel.cuh src/gemv_v3_config.h src/gemv_v3_excluded.h src/gemv_v3_defaults.h src/gemv_v4.h
TEST_HDRS:= tests/test_a/common/ref.h tests/test_a/common/tol.h tests/test_a/common/util.h tests/test_a/common/run.h tests/test_a/common/gen.h tests/test_a/common/repack.h tests/test_a/common/v3.h \
            tests/test_a/common/v4_repack.h
TESTS    := $(BUILD)/ref_selfcheck $(BUILD)/list_kernels $(BUILD)/test_decode $(BUILD)/test_golden $(BUILD)/test_args \
            $(BUILD)/test_random $(BUILD)/dev_timing $(BUILD)/test_layout \
            $(BUILD)/test_grid $(BUILD)/test_g2s $(BUILD)/v3_occupancy $(BUILD)/v3_sweep $(BUILD)/test_repeat

all: $(BUILD)/libgemv.a $(TESTS)

$(BUILD):
	mkdir -p $(BUILD) $(SASSDIR) $(SASS3)

# ptxas -v output (stderr) of the kernel objects: R3 writes all logs to results/sass/r3/ (R1 logs in results/sass/ kept as evidence)
$(BUILD)/gemv_v0.o: src/gemv_v0.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@ 2> $(SASS3)/ptxas_v0.txt || (cat $(SASS3)/ptxas_v0.txt; false)
	@! grep -i 'warning' $(SASS3)/ptxas_v0.txt
$(BUILD)/gemv_v1.o: src/gemv_v1.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@ 2> $(SASS3)/ptxas_v1.txt || (cat $(SASS3)/ptxas_v1.txt; false)
	@! grep -i 'warning' $(SASS3)/ptxas_v1.txt
# R3 objects: ptxas logs in results/sass/r3/
$(BUILD)/gemv_v1late.o: src/gemv_v1late.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@ 2> $(SASS3)/ptxas_v1late.txt || (cat $(SASS3)/ptxas_v1late.txt; false)
	@! grep -i 'warning' $(SASS3)/ptxas_v1late.txt
$(BUILD)/gemv_v2_%.o: src/gemv_v2_%.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@ 2> $(SASS3)/ptxas_v2_$*.txt || (cat $(SASS3)/ptxas_v2_$*.txt; false)
	@! grep -i 'warning' $(SASS3)/ptxas_v2_$*.txt
# R4 V3 objects: one TU per (format, accumulation), ptxas log ptxas_v3_<fmt>_<acc>.txt
$(BUILD)/gemv_v3_%.o: src/gemv_v3_%.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@ 2> $(SASS3)/ptxas_v3_$*.txt || (cat $(SASS3)/ptxas_v3_$*.txt; false)
	@! grep -i 'warning' $(SASS3)/ptxas_v3_$*.txt
$(BUILD)/gemv_registry.o: src/gemv_registry.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(BUILD)/libgemv.a: $(LIB_OBJS)
	ar rcs $@ $^

$(BUILD)/%: tests/test_a/%.cu $(BUILD)/libgemv.a $(HDRS) $(TEST_HDRS)
	$(NVCC) $(NVFLAGS) -Itests/test_a $< $(BUILD)/libgemv.a -o $@ -lpthread

clean:
	rm -rf $(BUILD)

# V4 (docs/V4_NOTES.md): gemv_v4.o is part of libgemv.a and registered (version 4, Layout::MMA16). The v4_* programs are
# dev/correctness tools that also include src/gemv_v4_kernel.cuh directly (template configs beyond the entry grid).
# v4_acc_error: NON-GATING tensor-core accumulation error measurement (V4_NOTES sec. 10), always exits 0.
# ptxas log of gemv_v4.o: PTXLOG4 (default results/sass/v4, the evidence file of V4_NOTES sec. 7).
PTXLOG4  ?= results/sass/v4
V4_TESTS := $(BUILD)/v4_probe $(BUILD)/v4_bench $(BUILD)/v4_test $(BUILD)/v4_repack_selfcheck $(BUILD)/v4_acc_error
v4: $(V4_TESTS)
$(V4_TESTS): src/gemv_v4_kernel.cuh tests/test_a/common/v4_repack.h tests/test_a/common/v4_time.h
$(V4_TESTS): NVFLAGS += -DV4_ALL_FMTS
$(BUILD)/gemv_v4.o: src/gemv_v4.cu src/gemv_v4.h src/gemv_v4_kernel.cuh $(HDRS) | $(BUILD)
	mkdir -p $(PTXLOG4)
	$(NVCC) $(NVFLAGS) -c $< -o $@ 2> $(PTXLOG4)/ptxas_v4.txt || (cat $(PTXLOG4)/ptxas_v4.txt; false)
	@! grep -i 'warning' $(PTXLOG4)/ptxas_v4.txt

.PHONY: all clean v4
