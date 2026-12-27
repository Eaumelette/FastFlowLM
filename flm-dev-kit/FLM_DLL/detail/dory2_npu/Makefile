# Dory 2.0 NPU engine (host-first). Linux build (g++-13); Windows CMake path later.
BUILD_DIR := ../../build/dory2_npu
FINAL_LIB_DIR := ../../build/lib
LIB_DIR := $(BUILD_DIR)/lib
BIN_DIR := $(BUILD_DIR)/bin
TARGET = $(LIB_DIR)/libdory2_npu.so

CXX := g++-13
include ../../flags.mk
CXX_FLAGS := -std=c++20 -fPIC -Wall -O3 -fopenmp
# No -ffast-math: the looped model has extreme activations and the state update
# miscompiled to NaN with fast-math enabled.
CXX_FLAGS += $(FLM_MARCH) -mavx512bf16 -mclflushopt
CXX_FLAGS += -I../../include -I$(XRT_ROOT)/include -I$(XRT_ROOT)/include/xrt
CXX_FLAGS += -MMD -MP
ifneq ($(DORY2_DEBUG),)
CXX_FLAGS += -DDORY2_BUILD_DEBUG
endif

LIB_FLAGS := -shared $(CXX_FLAGS) -Wl,-Bsymbolic-functions
LDFLAGS := -L$(XRT_ROOT)/lib -Wl,-rpath,'$$ORIGIN:$$ORIGIN/../lib' -fopenmp
LDFLAGS += -L../../../../src/lib/xrt -L../../build/lib
LDFLAGS += -lxrt_coreutil ../../../../src/lib/xrt/libaiebu.a
LDFLAGS += -lq4_npu_eXpress

SOURCES = $(wildcard *.cpp)
DEPS := $(SOURCES:.cpp=.d)

all: directories $(TARGET)
	cp $(TARGET) $(FINAL_LIB_DIR)

directories:
	mkdir -p $(FINAL_LIB_DIR) $(BIN_DIR) $(LIB_DIR)

$(TARGET): $(SOURCES) | directories
	$(CXX) $(LIB_FLAGS) -o $@ $^ $(LDFLAGS)

# Host harness (no NPU): prefill token ids, print top-k logprobs.
harness: all
	$(CXX) $(CXX_FLAGS) -o $(BIN_DIR)/dory2_host_run tools/dory2_host_run.cpp \
		-L$(LIB_DIR) -L$(FINAL_LIB_DIR) -ldory2_npu $(LDFLAGS) \
		-Wl,-rpath,'$$ORIGIN/../lib' -Wl,-rpath,'$$ORIGIN/../../lib'

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
.PHONY: all clean directories harness
