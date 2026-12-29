ENABLE_CHESSCC ?= 0
MODEL_TYPE := NB43_ATTN_DEC_Q8_S2
HOME_DIR := $(CURDIR)

include makefiles/common.mk
include makefiles/kernel.mk
include makefiles/bitstream.mk

.PHONY: all kernel link bitstream clean_all
all: bitstream
kernel: $(KERNEL_OBJS)
link: $(MLIR_O_DIR)/attn_dec_q8.mlir
bitstream: $(XCLBIN_TARGETS)
clean_all:
	rm -rf build
