# Standalone FlashDecoding xclbin for Nanbeige4.3-3B (8 KV heads, 48 Q heads, DH=128)
ENABLE_CHESSCC ?= 0
MODEL_TYPE := NB43_ATTN_DEC
HOME_DIR := $(CURDIR)

include makefiles/common.mk
include makefiles/kernel.mk
include makefiles/bitstream.mk

.PHONY: all kernel link bitstream clean_all

all: bitstream
kernel: $(KERNEL_OBJS)
link: $(MLIR_O_DIR)/attn_dec.mlir
bitstream: $(XCLBIN_TARGETS)

clean_all:
	rm -rf build
