MODEL_TYPE ?= DORY2_MVM8_Q4K
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
KERNEL_ARGS :=
IRON_ARGS :=
include makefiles/common.mk
include makefiles/kernel.mk
include makefiles/bitstream.mk
.PHONY: all kernel link bitstream clean_all
all: ${XCLBIN_TARGETS}
kernel: ${KERNEL_OBJS}
link: ${IRON_BOTH_MLIR_TARGET}
bitstream: ${XCLBIN_TARGETS}
clean_all:
	-@rm -rf build log routes
