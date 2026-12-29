# Standalone 32/32-tile Split-KV x2 Q8_0 FlashDecoding AIE2P overlay for Nanbeige4.3-3B (M=1..8)
# ALL 8 columns (0..7) x 2 CUs/col = 16 CUs (32/32 compute tiles ACTIVE!)
# Pair p (0..3): col 2*p runs Split 0 [0..half_blk), col 2*p+1 runs Split 1 [half_blk..n_blk)
# Zero inter-column routing! Q (8 prefix blocks = 17408 B/CU) prepended on MM2S[0] before K blocks!
# O buffer emits [6*128 bf16 (1536 B)][m[8] bf16 (16 B)][pad (16 B)][l[8] f32 (32 B)] = 1600 B/token!
import os
import sys
import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie
from aie.helpers.dialects.ext.scf import _for as range_

from utils import generate_tile_map, mlir_context, connect_port, AIE_CT_IP, AIE_MT_IP

M_MAX = 8
DH = 128
NQ_PER_CU = 6
NQ_PAD_PER_CU = 8
KV_BLK_BYTES = 2176               # 16*128 int8 (2048 B) + 16*4 bf16 (128 B)
KV_PAIR_BYTES = KV_BLK_BYTES * 2  # 4352 B
S_BYTES = 1920                    # 8*6*16*2 (1536 B) + 8*8*4 (256 B) + 8*8*2 m_out (128 B)
O_TOK_BF16 = NQ_PER_CU * DH + 32  # 768 + 32 = 800 bf16 = 1600 B (64B aligned!)


class DecQ8QKTile(AIE_CT_IP):
    def __init__(self, tile, ctx, shared_s, s_ty, stack_size=4096):
        super().__init__(tile, stack_size=stack_size, link_with="attn_qk_q8.o")
        self.q_ty = np.ndarray[(M_MAX * NQ_PAD_PER_CU * DH,), np.dtype[bfloat16]]
        self.k_ty = np.ndarray[(KV_BLK_BYTES,), np.dtype[np.uint8]]
        self.L_ty = ctx.data_tys["L_ty"]
        self.fn = ctx.func("attn_qk_q8", [self.q_ty, self.k_ty, self.k_ty, s_ty, s_ty, self.L_ty])

        # Q buffer (16 KB) populated from first 8 prefix blocks on k_buf0/1!
        self.q_buf = ctx.buffer(tile=self.located_tile, dtype=self.q_ty, name=f"q_{self.ct_row}_{self.ct_col}")
        self.k_buf0 = ctx.buffer(tile=self.located_tile, dtype=self.k_ty, name=f"k_0_{self.ct_row}_{self.ct_col}")
        self.k_buf1 = ctx.buffer(tile=self.located_tile, dtype=self.k_ty, name=f"k_1_{self.ct_row}_{self.ct_col}")
        self.s_buf0, self.s_buf1 = shared_s
        self.L_buf = ctx.buffer(f"RTP_L_attn_qk_q8_{self.ct_row}_{self.ct_col}", self.located_tile, self.L_ty, use_write_rtp=True)

        self.k_prod = aie.lock(self.ct, lock_id=2, init=2)
        self.k_cons = aie.lock(self.ct, lock_id=3, init=0)
        self.s_prod = aie.lock(self.ct, lock_id=4, init=2)
        self.s_cons = aie.lock(self.ct, lock_id=5, init=0)
        self.l_prod = aie.lock(self.ct, lock_id=6, init=2)
        self.l_cons = aie.lock(self.ct, lock_id=7, init=0)

        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.fn(self.q_buf, self.k_buf0, self.k_buf1, self.s_buf0, self.s_buf1, self.L_buf)

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[1], chain=block[3])
            with block[1]:
                aie.use_lock(self.k_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf0)
                aie.use_lock(self.k_cons, aie.LockAction.Release, value=1)
                aie.next_bd(block[2])
            with block[2]:
                aie.use_lock(self.k_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf1)
                aie.use_lock(self.k_cons, aie.LockAction.Release, value=1)
                aie.next_bd(block[1])
            with block[3]:
                aie.EndOp()

    def __call__(self):
        pass


class DecQ8KVTile(AIE_CT_IP):
    def __init__(self, tile, ctx, s_ty, stack_size=5120):
        super().__init__(tile, stack_size=stack_size, link_with="attn_kv_q8.o")
        self.v_ty = np.ndarray[(KV_BLK_BYTES,), np.dtype[np.uint8]]
        self.o_ty = np.ndarray[(O_TOK_BF16,), np.dtype[bfloat16]]
        self.y_ty = np.ndarray[(2 * 16 * 64,), np.dtype[np.float32]]
        self.L_ty = ctx.data_tys["L_ty"]
        self.fn = ctx.func("attn_kv_q8", [s_ty, s_ty, self.v_ty, self.v_ty, self.o_ty,
                                          self.y_ty, self.y_ty, self.y_ty, self.y_ty, self.L_ty])

        self.L_buf = ctx.buffer(f"RTP_L_attn_kv_q8_{self.ct_row}_{self.ct_col}", self.located_tile, self.L_ty, use_write_rtp=True)
        self.s_buf0 = ctx.buffer(f"s_shared_0_{self.ct_row}_{self.ct_col}", tile=self.located_tile, dtype=s_ty)
        self.s_buf1 = ctx.buffer(f"s_shared_1_{self.ct_row}_{self.ct_col}", tile=self.located_tile, dtype=s_ty)
        self.v_buf0 = ctx.buffer(tile=self.located_tile, dtype=self.v_ty, name=f"v_0_{self.ct_row}_{self.ct_col}")
        self.v_buf1 = ctx.buffer(tile=self.located_tile, dtype=self.v_ty, name=f"v_1_{self.ct_row}_{self.ct_col}")
        self.o_buf = ctx.buffer(tile=self.located_tile, dtype=self.o_ty, name=f"o_{self.ct_row}_{self.ct_col}")
        self.y_buf0 = ctx.buffer(tile=self.located_tile, dtype=self.y_ty, name=f"y_0_{self.ct_row}_{self.ct_col}")
        self.y_buf1 = ctx.buffer(tile=self.located_tile, dtype=self.y_ty, name=f"y_1_{self.ct_row}_{self.ct_col}")
        self.y_buf2 = ctx.buffer(tile=self.located_tile, dtype=self.y_ty, name=f"y_2_{self.ct_row}_{self.ct_col}")
        self.y_buf3 = ctx.buffer(tile=self.located_tile, dtype=self.y_ty, name=f"y_3_{self.ct_row}_{self.ct_col}")

        self.o_prod = aie.lock(self.ct, lock_id=0, init=1)
        self.o_cons = aie.lock(self.ct, lock_id=1, init=0)
        self.v_prod = aie.lock(self.ct, lock_id=2, init=2)
        self.v_cons = aie.lock(self.ct, lock_id=3, init=0)
        self.s_prod = aie.lock(self.ct, lock_id=4, init=2)
        self.s_cons = aie.lock(self.ct, lock_id=5, init=0)

        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.fn(self.s_buf0, self.s_buf1, self.v_buf0, self.v_buf1, self.o_buf,
                        self.y_buf0, self.y_buf1, self.y_buf2, self.y_buf3, self.L_buf)

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[1], chain=block[3])
            with block[1]:
                aie.use_lock(self.v_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf0)
                aie.use_lock(self.v_cons, aie.LockAction.Release, value=1)
                aie.next_bd(block[2])
            with block[2]:
                aie.use_lock(self.v_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf1)
                aie.use_lock(self.v_cons, aie.LockAction.Release, value=1)
                aie.next_bd(block[1])
            with block[3]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[4], chain=block[5])
            with block[4]:
                aie.use_lock(self.o_cons, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.o_buf)
                aie.use_lock(self.o_prod, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])
            with block[5]:
                aie.EndOp()

    def __call__(self):
        pass


class DecQ8MemTile(AIE_MT_IP):
    def __init__(self, tile):
        super().__init__(tile)
        mem_ty = np.ndarray[(KV_PAIR_BYTES,), np.dtype[np.uint8]]
        self.k_buf0 = aie.buffer(self.mt, mem_ty, name=f"k_mt_0_{self.mt_row}_{self.mt_col}")
        self.k_buf1 = aie.buffer(self.mt, mem_ty, name=f"k_mt_1_{self.mt_row}_{self.mt_col}")
        self.v_buf0 = aie.buffer(self.mt, mem_ty, name=f"v_mt_0_{self.mt_row}_{self.mt_col}")
        self.v_buf1 = aie.buffer(self.mt, mem_ty, name=f"v_mt_1_{self.mt_row}_{self.mt_col}")

        self.k_prod = aie.lock(self.mt, lock_id=0, init=2)
        self.k_p0   = aie.lock(self.mt, lock_id=1, init=0)
        self.k_p1   = aie.lock(self.mt, lock_id=2, init=0)
        self.v_prod = aie.lock(self.mt, lock_id=3, init=2)
        self.v_p0   = aie.lock(self.mt, lock_id=4, init=0)
        self.v_p1   = aie.lock(self.mt, lock_id=5, init=0)

        @aie.memtile_dma(self.mt)
        def dma_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])
            with block[1]:
                aie.use_lock(self.k_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf0)
                aie.use_lock(self.k_p0, aie.LockAction.Release, value=1)
                aie.next_bd(block[2])
            with block[2]:
                aie.use_lock(self.k_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf1)
                aie.use_lock(self.k_p0, aie.LockAction.Release, value=1)
                aie.next_bd(block[1])
            with block[3]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[4], chain=block[6])
            with block[4]:
                aie.use_lock(self.k_p0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf0, offset=0, len=KV_BLK_BYTES)
                aie.use_lock(self.k_p1, aie.LockAction.Release, value=1)
                aie.next_bd(block[5])
            with block[5]:
                aie.use_lock(self.k_p0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf1, offset=0, len=KV_BLK_BYTES)
                aie.use_lock(self.k_p1, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])
            with block[6]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=1, dest=block[7], chain=block[9])
            with block[7]:
                aie.use_lock(self.k_p1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf0, offset=KV_BLK_BYTES, len=KV_BLK_BYTES)
                aie.use_lock(self.k_prod, aie.LockAction.Release, value=1)
                aie.next_bd(block[8])
            with block[8]:
                aie.use_lock(self.k_p1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf1, offset=KV_BLK_BYTES, len=KV_BLK_BYTES)
                aie.use_lock(self.k_prod, aie.LockAction.Release, value=1)
                aie.next_bd(block[7])
            with block[9]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[10], chain=block[12])
            with block[10]:
                aie.use_lock(self.v_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf0)
                aie.use_lock(self.v_p0, aie.LockAction.Release, value=1)
                aie.next_bd(block[11])
            with block[11]:
                aie.use_lock(self.v_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf1)
                aie.use_lock(self.v_p0, aie.LockAction.Release, value=1)
                aie.next_bd(block[10])
            with block[12]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=2, dest=block[13], chain=block[15])
            with block[13]:
                aie.use_lock(self.v_p0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf0, offset=0, len=KV_BLK_BYTES)
                aie.use_lock(self.v_p1, aie.LockAction.Release, value=1)
                aie.next_bd(block[14])
            with block[14]:
                aie.use_lock(self.v_p0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf1, offset=0, len=KV_BLK_BYTES)
                aie.use_lock(self.v_p1, aie.LockAction.Release, value=1)
                aie.next_bd(block[13])
            with block[15]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=3, dest=block[16], chain=block[18])
            with block[16]:
                aie.use_lock(self.v_p1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf0, offset=KV_BLK_BYTES, len=KV_BLK_BYTES)
                aie.use_lock(self.v_prod, aie.LockAction.Release, value=1)
                aie.next_bd(block[17])
            with block[17]:
                aie.use_lock(self.v_p1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf1, offset=KV_BLK_BYTES, len=KV_BLK_BYTES)
                aie.use_lock(self.v_prod, aie.LockAction.Release, value=1)
                aie.next_bd(block[16])
            with block[18]:
                aie.EndOp()

    def __call__(self):
        pass


def build():
    with mlir_mod_ctx() as mctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            IT, MT, CT = generate_tile_map(6, 8)
            ctx = mlir_context()
            ctx.data_ty("L_ty", (16,), np.dtype[np.int32])  # 64B aligned
            s_ty = np.ndarray[(S_BYTES,), np.dtype[np.uint8]]  # 1920 B (64B aligned)

            # ALL 8 columns 0..7 are 100% identical independent vertical stacks (32/32 compute tiles!)
            for col in range(8):
                mt = DecQ8MemTile(MT[col])
                connect_port(IT[col].MM2S[0], mt.S2MM[0])
                connect_port(IT[col].MM2S[1], mt.S2MM[1])
                for cu in range(2):
                    kv = DecQ8KVTile(CT[cu * 2 + 1][col], ctx, s_ty, stack_size=5120)
                    qk = DecQ8QKTile(CT[cu * 2][col], ctx, [kv.s_buf0, kv.s_buf1], s_ty, stack_size=4096)
                    connect_port(mt.MM2S[cu], qk.S2MM[1])
                    connect_port(mt.MM2S[2 + cu], kv.S2MM[1])
                    connect_port(kv.MM2S[0], IT[col].S2MM[cu])

        print(mctx.module)


if __name__ == "__main__":
    build()

