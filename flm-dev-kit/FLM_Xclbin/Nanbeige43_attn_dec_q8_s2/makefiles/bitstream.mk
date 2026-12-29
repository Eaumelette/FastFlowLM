MLIR_O_DIR := build/$(MODEL_TYPE)/mlir
BITSTREAM_O_DIR := build/$(MODEL_TYPE)/bitstream
IRON_SRC := $(HOME_DIR)/iron/attn_dec_q8_aie.py
MLIR_TARGET := $(MLIR_O_DIR)/attn_dec_q8.mlir
XCLBIN_TARGET := $(BITSTREAM_O_DIR)/from_iron/nb43_attn_dec_q8_s2.xclbin
.PRECIOUS: $(MLIR_TARGET)
AIECC_FLAGS := --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge

$(MLIR_TARGET): $(IRON_SRC) $(HOME_DIR)/iron/utils.py
	mkdir -p $(@D)
	python3 $< > $@

$(XCLBIN_TARGET): $(MLIR_TARGET) $(KERNEL_OBJS)
	mkdir -p $(@D)
	cp $(KERNEL_OBJS) $(@D)
	cd $(@D) && aiecc.py $(AIECC_FLAGS) --aie-generate-xclbin \
		--xclbin-name=$(@F) ../../mlir/attn_dec_q8.mlir
	mkdir -p build/$(MODEL_TYPE)/xclbins
	cp $(@) build/$(MODEL_TYPE)/xclbins/nb43_attn_dec_q8_s2.xclbin
	cat $(@D)/*/input_with_addresses.mlir | grep "%RTP" | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | tee build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt
	@grep -hoE 'address = [0-9]+ : i32.*sym_name = "[^"]+"' $(@D)/*/input_with_addresses.mlir \
	  | sed -E 's/address = ([0-9]+).*sym_name = "([^"]+)"/\1 \2/' \
	  | awk '$$1 % 64 != 0 { printf "error: buffer %s at address %s is not 64-byte aligned\n", $$2, $$1; bad = 1 } \
	         END { if (bad) exit 1 }'
	@bash $(HOME_DIR)/makefiles/check_peano_stack.sh $(@D)/*/*.elf

XCLBIN_TARGETS += $(XCLBIN_TARGET)
