# Copyright (c) 2026 dory2-flm contributors.
# 8 cols x 4 cores = 32 cores, 16 shim MM2S weight channels, X_SPLIT=1, W_SLOTS=8, ZERO RTP.

from aie.dialects import aie
from aie.helpers.dialects.ext.scf import _for as range_
from typing import List
from utils import mlir_context, tile_with_location, connect_dma, lock_acquire, lock_release

X_PKT_ID = 0
W_PKT_ID = 1
X_LO_PKT_ID = 2
W_SLOTS = 4  # memtile BD limit: 6 weight rings * 4 = 24 BDs (+ 5*2 = 10 y BDs)


def mvm8_x(tile: tile_with_location, mctx: mlir_context):
    ct = tile.tile
    x_buffer = aie.buffer(tile=ct, datatype=mctx.x_ty, name=f"x_{tile.row}_{tile.col}")
    x_prod_lock = aie.lock(ct, lock_id=0, init=2)
    x_cons_lock = aie.lock(ct, lock_id=1, init=0)
    return x_buffer, x_prod_lock, x_cons_lock


def mvm8_tile(tile: tile_with_location, mctx: mlir_context, x, x_pair):
    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col
    x_buffer, x_prod_lock, x_cons_lock = x
    w_buffer_0 = aie.buffer(tile=ct, datatype=mctx.w_ty, name=f"w_0_{ct_row}_{ct_col}")
    w_buffer_1 = aie.buffer(tile=ct, datatype=mctx.w_ty, name=f"w_1_{ct_row}_{ct_col}")
    y_buffer_0 = aie.buffer(tile=ct, datatype=mctx.y_ty, name=f"y_0_{ct_row}_{ct_col}")
    y_buffer_1 = aie.buffer(tile=ct, datatype=mctx.y_ty, name=f"y_1_{ct_row}_{ct_col}")
    w_prod_lock = aie.lock(ct, lock_id=2, init=2)
    w_cons_lock = aie.lock(ct, lock_id=3, init=0)
    y_prod_lock = aie.lock(ct, lock_id=4, init=2)
    y_cons_lock = aie.lock(ct, lock_id=5, init=0)

    @aie.core(ct, link_with="dory2_mvm8.o", stack_size=1024 * 3)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            (xh, xh_prod, xh_cons), (xl, xl_prod, xl_cons) = x_pair
            lock_acquire(xh_cons, 1)
            lock_acquire(xl_cons, 1)
            mctx.dory2_mvm8_q4k(y_buffer_0, y_buffer_1, w_buffer_0, w_buffer_1, xh, xl)
            lock_release(xh_prod, 1)
            lock_release(xl_prod, 1)

    @aie.mem(ct)
    def mem_body(block):
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])
        with block[1]:
            lock_acquire(x_prod_lock, 2)
            aie.dma_bd(x_buffer)
            lock_release(x_cons_lock, 2)
            aie.next_bd(block[1])
        with block[3]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[4], chain=block[6])
        with block[4]:
            lock_acquire(w_prod_lock, 1)
            aie.dma_bd(w_buffer_0)
            lock_release(w_cons_lock, 1)
            aie.next_bd(block[5])
        with block[5]:
            lock_acquire(w_prod_lock, 1)
            aie.dma_bd(w_buffer_1)
            lock_release(w_cons_lock, 1)
            aie.next_bd(block[4])
        with block[6]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[7], chain=block[9])
        with block[7]:
            lock_acquire(y_cons_lock, 1)
            aie.dma_bd(y_buffer_0)
            lock_release(y_prod_lock, 1)
            aie.next_bd(block[8])
        with block[8]:
            lock_acquire(y_cons_lock, 1)
            aie.dma_bd(y_buffer_1)
            lock_release(y_prod_lock, 1)
            aie.next_bd(block[7])
        with block[9]:
            aie.EndOp()


def _build_dma_chains(block, chains):
    starts = [0]
    bd_ids = []
    next_id = 1
    for _, _, bds in chains:
        bd_ids.append(list(range(next_id, next_id + len(bds))))
        next_id += len(bds)
        starts.append(next_id)
        next_id += 1
    end_id = starts.pop()
    for ci, (direction, channel, bds) in enumerate(chains):
        nxt = block[starts[ci + 1]] if ci + 1 < len(chains) else block[end_id]
        def emit_start():
            aie.dma_start(channel_dir=direction, channel_index=channel, dest=block[bd_ids[ci][0]], chain=nxt)
        if ci == 0:
            emit_start()
        else:
            with block[starts[ci]]:
                emit_start()
        for bi, (buf, offset, length, acq, rel) in enumerate(bds):
            with block[bd_ids[ci][bi]]:
                lock_acquire(acq, 1)
                if length is None:
                    aie.dma_bd(buf)
                else:
                    aie.dma_bd(buf, offset=offset, len=length)
                lock_release(rel, 1)
                aie.next_bd(block[bd_ids[ci][(bi + 1) % len(bds)]])
    with block[end_id]:
        aie.EndOp()


def mvm8_memtile(tile: tile_with_location, mctx: mlir_context):
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col
    W = mctx.W_BLOCK_SIZE
    Y = mctx.Y_CORE

    w_a = [aie.buffer(tile=mt, datatype=mctx.w_mem_ty, name=f"wa_{i}_{mt_row}_{mt_col}") for i in range(W_SLOTS)]
    w_b = [aie.buffer(tile=mt, datatype=mctx.w_mem_ty, name=f"wb_{i}_{mt_row}_{mt_col}") for i in range(W_SLOTS)]
    y_buffers = [
        aie.buffer(tile=mt, datatype=mctx.y_mem_ty, name=f"y_0_{mt_row}_{mt_col}"),
        aie.buffer(tile=mt, datatype=mctx.y_mem_ty, name=f"y_1_{mt_row}_{mt_col}"),
    ]

    wa_prod_lock   = aie.lock(mt, lock_id=0, init=W_SLOTS)
    wa_cons_lock_0 = aie.lock(mt, lock_id=1, init=0)
    wa_cons_lock_1 = aie.lock(mt, lock_id=2, init=0)
    wb_prod_lock   = aie.lock(mt, lock_id=3, init=W_SLOTS)
    wb_cons_lock_0 = aie.lock(mt, lock_id=4, init=0)
    wb_cons_lock_1 = aie.lock(mt, lock_id=5, init=0)
    y_prod_lock_0  = aie.lock(mt, lock_id=6, init=2)
    y_prod_lock_1  = aie.lock(mt, lock_id=7, init=0)
    y_prod_lock_2  = aie.lock(mt, lock_id=8, init=0)
    y_prod_lock_3  = aie.lock(mt, lock_id=9, init=0)
    y_cons_lock    = aie.lock(mt, lock_id=10, init=0)

    chains = [
        (aie.DMAChannelDir.S2MM, 1, [(b, 0, None, wa_prod_lock, wa_cons_lock_0) for b in w_a]),
        (aie.DMAChannelDir.MM2S, 1, [(b, 0, W, wa_cons_lock_0, wa_cons_lock_1) for b in w_a]),
        (aie.DMAChannelDir.MM2S, 2, [(b, W, W, wa_cons_lock_1, wa_prod_lock) for b in w_a]),
        (aie.DMAChannelDir.S2MM, 0, [(b, 0, None, wb_prod_lock, wb_cons_lock_0) for b in w_b]),
        (aie.DMAChannelDir.MM2S, 3, [(b, 0, W, wb_cons_lock_0, wb_cons_lock_1) for b in w_b]),
        (aie.DMAChannelDir.MM2S, 4, [(b, W, W, wb_cons_lock_1, wb_prod_lock) for b in w_b]),
        (aie.DMAChannelDir.S2MM, 2, [(b, 0,     Y, y_prod_lock_0, y_prod_lock_1) for b in y_buffers]),
        (aie.DMAChannelDir.S2MM, 3, [(b, Y,     Y, y_prod_lock_1, y_prod_lock_2) for b in y_buffers]),
        (aie.DMAChannelDir.S2MM, 4, [(b, Y * 2, Y, y_prod_lock_2, y_prod_lock_3) for b in y_buffers]),
        (aie.DMAChannelDir.S2MM, 5, [(b, Y * 3, Y, y_prod_lock_3, y_cons_lock) for b in y_buffers]),
        (aie.DMAChannelDir.MM2S, 5, [(b, 0, None, y_cons_lock, y_prod_lock_0) for b in y_buffers]),
    ]

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        _build_dma_chains(block, chains)


def mvm8_column(CTs: List[tile_with_location], MT: tile_with_location,
                IT: tile_with_location, XIT: tile_with_location,
                mctx: mlir_context, w_pkt_id: int = -1):
    mvm8_memtile(MT, mctx)
    connect_dma(IT, MT, 1, 1)
    connect_dma(IT, MT, 0, 0, pkt_id=w_pkt_id)
    xs = [mvm8_x(core, mctx) for core in CTs]
    for i, core in enumerate(CTs):
        pair = (xs[i & ~1], xs[i | 1])
        mvm8_tile(core, mctx, xs[i], pair)
        connect_dma(XIT, core, 0, 0, pkt_id=(X_LO_PKT_ID if i % 2 else X_PKT_ID))
        connect_dma(MT, core, i + 1, 1)
        connect_dma(core, MT, 0, i + 2)
    connect_dma(MT, IT, 5, 0)
