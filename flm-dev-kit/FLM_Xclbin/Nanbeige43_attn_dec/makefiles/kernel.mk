KERNEL_O_DIR := build/$(MODEL_TYPE)/kernels
KERNEL_SRCS := $(HOME_DIR)/kernels/attn_qk.cc $(HOME_DIR)/kernels/attn_kv.cc
KERNEL_OBJS := $(KERNEL_O_DIR)/attn_qk.o $(KERNEL_O_DIR)/attn_kv.o
KERNEL_HEADERS := $(wildcard $(HOME_DIR)/kernels/*.h) $(wildcard $(HOME_DIR)/kernels/*.hpp)

# Peano workaround: -O1 on attn_qk.o and attn_kv.o prevents ctx>=128 do/while miscompile & keeps stack small
$(KERNEL_O_DIR)/attn_qk.o: KERNEL_PEANO_EXTRA := -O1
$(KERNEL_O_DIR)/attn_kv.o: KERNEL_PEANO_EXTRA := -O1

$(KERNEL_O_DIR)/%.o: $(HOME_DIR)/kernels/%.cc $(KERNEL_HEADERS)
	mkdir -p $(@D)
	cd $(@D) && $(PEANO_INSTALL_DIR)/bin/clang++ $(PEANOWRAP2P_FLAGS) $(KERNEL_PEANO_EXTRA) -DNPU2 -I $(HOME_DIR)/kernels -c $< -o $(@F)
