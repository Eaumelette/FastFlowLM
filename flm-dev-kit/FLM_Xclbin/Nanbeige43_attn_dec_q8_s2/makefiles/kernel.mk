KERNEL_O_DIR := build/$(MODEL_TYPE)/kernels
KERNEL_OBJS := $(KERNEL_O_DIR)/attn_qk_q8.o $(KERNEL_O_DIR)/attn_kv_q8.o
KERNEL_HEADERS := $(wildcard $(HOME_DIR)/kernels/*.h) $(wildcard $(HOME_DIR)/kernels/*.hpp)

# Test -O2 with AIE_LOCK_LOOP_CTR (volatile) for VLIW pipelining on inner loops
$(KERNEL_O_DIR)/attn_qk_q8.o: KERNEL_PEANO_EXTRA := -O2
$(KERNEL_O_DIR)/attn_kv_q8.o: KERNEL_PEANO_EXTRA := -O2

$(KERNEL_O_DIR)/%.o: $(HOME_DIR)/kernels/%.cc $(KERNEL_HEADERS)
	mkdir -p $(@D)
	cd $(@D) && $(PEANO_INSTALL_DIR)/bin/clang++ $(PEANOWRAP2P_FLAGS) $(KERNEL_PEANO_EXTRA) -DNPU2 -I $(HOME_DIR)/kernels -c $< -o $(@F)
