# Standalone FlashDecoding AIE2P overlay for Nanbeige4.3-3B
# 4 KV-streaming columns (0, 2, 4, 6) x 2 CUs/col = 8 CUs (all 8 KV heads in parallel)
# Adjacent columns (1, 3, 5, 7) carry Q input (MM2S[0,1]) and O output (S2MM[0,1]) with 1-col hops!
import os
import sys
import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie
from aie.helpers.dialects.ext.scf import _for as range_

from utils import generate_tile_map, mlir_context, connect_port, AIE_CT_IP, AIE_MT_IP

DH = 128
NQ_PER_CU = 6
NQ_PAD_PER_CU = 8
LC = 16


class DecQKTile(AIE_CT_IP):
    dtype = np.dtype[bfloat16]

    def __init__(self, tile, ctx, shared_s, s_ty, stack_size=1024):
        super().__init__(tile, stack_size=stack_size, link_with="attn_qk.o")
        self.q_ty = np.ndarray[(NQ_PAD_PER_CU * DH,), self.dtype]
        self.k_ty = np.ndarray[(LC, DH), self.dtype]
        self.L_ty = ctx.data_tys["L_ty"]
        self.fn = ctx.func("attn_qk", [self.q_ty, self.q_ty, self.k_ty, self.k_ty, s_ty, s_ty, self.L_ty])

        self.q_buf0 = ctx.buffer(tile=self.located_tile, dtype=self.q_ty, name=f"q_0_{self.ct_row}_{self.ct_col}")
        self.q_buf1 = ctx.buffer(tile=self.located_tile, dtype=self.q_ty, name=f"q_1_{self.ct_row}_{self.ct_col}")
        self.k_buf0 = ctx.buffer(tile=self.located_tile, dtype=self.k_ty, name=f"k_0_{self.ct_row}_{self.ct_col}")
        self.k_buf1 = ctx.buffer(tile=self.located_tile, dtype=self.k_ty, name=f"k_1_{self.ct_row}_{self.ct_col}")
        self.s_buf0, self.s_buf1 = shared_s
        self.L_buf = ctx.buffer(f"RTP_L_attn_qk_core_{self.ct_row}_{self.ct_col}", self.located_tile, self.L_ty, use_write_rtp=True)

        self.q_prod = aie.lock(self.ct, lock_id=0, init=2)
        self.q_cons = aie.lock(self.ct, lock_id=1, init=0)
        self.k_prod = aie.lock(self.ct, lock_id=2, init=2)
        self.k_cons = aie.lock(self.ct, lock_id=3, init=0)
        self.s_prod = aie.lock(self.ct, lock_id=4, init=2)
        self.s_cons = aie.lock(self.ct, lock_id=5, init=0)
        self.l_prod = aie.lock(self.ct, lock_id=6, init=2)
        self.l_cons = aie.lock(self.ct, lock_id=7, init=0)

        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.fn(self.q_buf0, self.q_buf1, self.k_buf0, self.k_buf1, self.s_buf0, self.s_buf1, self.L_buf)

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])
            with block[1]:
                aie.use_lock(self.q_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.q_buf0)
                aie.use_lock(self.q_cons, aie.LockAction.Release, value=1)
                aie.next_bd(block[2])
            with block[2]:
                aie.use_lock(self.q_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.q_buf1)
                aie.use_lock(self.q_cons, aie.LockAction.Release, value=1)
                aie.next_bd(block[1])
            with block[3]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[4], chain=block[6])
            with block[4]:
                aie.use_lock(self.k_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf0)
                aie.use_lock(self.k_cons, aie.LockAction.Release, value=1)
                aie.next_bd(block[5])
            with block[5]:
                aie.use_lock(self.k_prod, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf1)
                aie.use_lock(self.k_cons, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])
            with block[6]:
                aie.EndOp()

    def __call__(self):
        pass


class DecKVTile(AIE_CT_IP):
    dtype = np.dtype[bfloat16]

    def __init__(self, tile, ctx, s_ty, stack_size=4096):
        super().__init__(tile, stack_size=stack_size, link_with="attn_kv.o")
        self.v_ty = np.ndarray[(LC, DH), self.dtype]
        self.o_ty = np.ndarray[(NQ_PER_CU * DH,), self.dtype]
        self.L_ty = ctx.data_tys["L_ty"]
        self.fn = ctx.func("attn_kv", [s_ty, s_ty, self.v_ty, self.v_ty, self.o_ty, self.o_ty, self.L_ty])

        self.L_buf = ctx.buffer(f"RTP_L_attn_kv_core_{self.ct_row}_{self.ct_col}", self.located_tile, self.L_ty, use_write_rtp=True)
        self.s_buf0 = ctx.buffer(f"s_shared_0_{self.ct_row}_{self.ct_col}", tile=self.located_tile, dtype=s_ty)
        self.s_buf1 = ctx.buffer(f"s_shared_1_{self.ct_row}_{self.ct_col}", tile=self.located_tile, dtype=s_ty)
        self.v_buf0 = ctx.buffer(tile=self.located_tile, dtype=self.v_ty, name=f"v_0_{self.ct_row}_{self.ct_col}")
        self.v_buf1 = ctx.buffer(tile=self.located_tile, dtype=self.v_ty, name=f"v_1_{self.ct_row}_{self.ct_col}")
        self.o_buf0 = ctx.buffer(tile=self.located_tile, dtype=self.o_ty, name=f"o_0_{self.ct_row}_{self.ct_col}")
        self.o_buf1 = ctx.buffer(tile=self.located_tile, dtype=self.o_ty, name=f"o_1_{self.ct_row}_{self.ct_col}")

        self.o_prod = aie.lock(self.ct, lock_id=0, init=2)
        self.o_cons = aie.lock(self.ct, lock_id=1, init=0)
        self.v_prod = aie.lock(self.ct, lock_id=2, init=2)
        self.v_cons = aie.lock(self.ct, lock_id=3, init=0)
        self.s_prod = aie.lock(self.ct, lock_id=4, init=2)
        self.s_cons = aie.lock(self.ct, lock_id=5, init=0)

        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.fn(self.s_buf0, self.s_buf1, self.v_buf0, self.v_buf1, self.o_buf0, self.o_buf1, self.L_buf)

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
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[4], chain=block[6])
            with block[4]:
                aie.use_lock(self.o_cons, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.o_buf0, offset=0, len=NQ_PER_CU * DH,
                           dimensions=[(NQ_PER_CU, 8), (DH // 8, NQ_PER_CU * 8), (8, 1)])
                aie.use_lock(self.o_prod, aie.LockAction.Release, value=1)
                aie.next_bd(block[5])
            with block[5]:
                aie.use_lock(self.o_cons, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.o_buf1, offset=0, len=NQ_PER_CU * DH,
                           dimensions=[(NQ_PER_CU, 8), (DH // 8, NQ_PER_CU * 8), (8, 1)])
                aie.use_lock(self.o_prod, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])
            with block[6]:
                aie.EndOp()

    def __call__(self):
        pass


class DecMemTile(AIE_MT_IP):
    def __init__(self, tile):
        super().__init__(tile)
        row_sz = 2 * DH  # 256 bf16 (2 KV heads)
        cu_off = DH      # 128 bf16
        mem_ty = np.ndarray[(LC, row_sz), np.dtype[bfloat16]]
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

        k_order = [(DH // 8, 8), (LC, row_sz), (8, 1)]
        v_order = [(2, (LC // 2) * row_sz), (DH // 8, 8), (8, row_sz), (8, 1)]
        ln = cu_off * LC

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
                aie.dma_bd(self.k_buf0, offset=0, len=ln, dimensions=k_order)
                aie.use_lock(self.k_p1, aie.LockAction.Release, value=1)
                aie.next_bd(block[5])
            with block[5]:
                aie.use_lock(self.k_p0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf1, offset=0, len=ln, dimensions=k_order)
                aie.use_lock(self.k_p1, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])
            with block[6]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=1, dest=block[7], chain=block[9])
            with block[7]:
                aie.use_lock(self.k_p1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf0, offset=cu_off, len=ln, dimensions=k_order)
                aie.use_lock(self.k_prod, aie.LockAction.Release, value=1)
                aie.next_bd(block[8])
            with block[8]:
                aie.use_lock(self.k_p1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.k_buf1, offset=cu_off, len=ln, dimensions=k_order)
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
                aie.dma_bd(self.v_buf0, offset=0, len=ln, dimensions=v_order)
                aie.use_lock(self.v_p1, aie.LockAction.Release, value=1)
                aie.next_bd(block[14])
            with block[14]:
                aie.use_lock(self.v_p0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf1, offset=0, len=ln, dimensions=v_order)
                aie.use_lock(self.v_p1, aie.LockAction.Release, value=1)
                aie.next_bd(block[13])
            with block[15]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=3, dest=block[16], chain=block[18])
            with block[16]:
                aie.use_lock(self.v_p1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf0, offset=cu_off, len=ln, dimensions=v_order)
                aie.use_lock(self.v_prod, aie.LockAction.Release, value=1)
                aie.next_bd(block[17])
            with block[17]:
                aie.use_lock(self.v_p1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.v_buf1, offset=cu_off, len=ln, dimensions=v_order)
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
            ctx.data_ty("L_ty", (16,), np.dtype[np.int32])  # 64-byte aligned
            s_ty = np.ndarray[(NQ_PAD_PER_CU * 16 + 32, 1), np.dtype[bfloat16]]  # 320 B (64B aligned)

            for pair in range(4):
                c_kv = pair * 2       # cols 0, 2, 4, 6
                c_qo = pair * 2 + 1   # cols 1, 3, 5, 7 (1-hop neighbor!)
                mt = DecMemTile(MT[c_kv])
                connect_port(IT[c_kv].MM2S[0], mt.S2MM[0])
                connect_port(IT[c_kv].MM2S[1], mt.S2MM[1])
                for cu in range(2):
                    kv = DecKVTile(CT[cu * 2 + 1][c_kv], ctx, s_ty, stack_size=4096)
                    qk = DecQKTile(CT[cu * 2][c_kv], ctx, [kv.s_buf0, kv.s_buf1], s_ty, stack_size=1024)
                    connect_port(mt.MM2S[cu], qk.S2MM[1])
                    connect_port(mt.MM2S[2 + cu], kv.S2MM[1])
                    connect_port(IT[c_qo].MM2S[cu], qk.S2MM[0])
                    connect_port(kv.MM2S[0], IT[c_qo].S2MM[cu])

        print(mctx.module)


if __name__ == "__main__":
    build()
