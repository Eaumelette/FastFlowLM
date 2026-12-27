# Copyright (c) 2026 dory2-flm contributors.
# 8 cols x 4 rows = 32 cores, 16 shim MM2S + 16 shim S2MM, ZERO RTP, ZERO packet switching.
# Each column handles 1 key head (HK=8). Each core owns 3 value heads (HV=96 = 8*4*3).

from aie.dialects import aie
from aie.helpers.dialects.ext.scf import _for as range_
from typing import List
from utils import mlir_context, tile_with_location, connect_dma, lock_acquire, lock_release

SLOTS = 2  # ping-pong on memtile


def dory2_gdp_tile(tile: tile_with_location, mctx: mlir_context):
    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    in_0 = aie.buffer(tile=ct, datatype=mctx.in_ty, name=f"in_0_{ct_row}_{ct_col}")
    in_1 = aie.buffer(tile=ct, datatype=mctx.in_ty, name=f"in_1_{ct_row}_{ct_col}")
    out_0 = aie.buffer(tile=ct, datatype=mctx.out_ty, name=f"out_0_{ct_row}_{ct_col}")
    out_1 = aie.buffer(tile=ct, datatype=mctx.out_ty, name=f"out_1_{ct_row}_{ct_col}")
    s_buf = aie.buffer(tile=ct, datatype=mctx.s_ty, name=f"s_{ct_row}_{ct_col}")

    in_prod_lock = aie.lock(ct, lock_id=0, init=2)
    in_cons_lock = aie.lock(ct, lock_id=1, init=0)
    out_prod_lock = aie.lock(ct, lock_id=2, init=2)
    out_cons_lock = aie.lock(ct, lock_id=3, init=0)

    @aie.core(ct, link_with="dory2_gdp.o", stack_size=1024 * 4)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            mctx.dory2_gdp(out_0, out_1, in_0, in_1, s_buf)

    @aie.mem(ct)
    def mem_body(block):
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])
        with block[1]:
            lock_acquire(in_prod_lock, 1)
            aie.dma_bd(in_0)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[2])
        with block[2]:
            lock_acquire(in_prod_lock, 1)
            aie.dma_bd(in_1)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[1])
        with block[3]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[4], chain=block[6])
        with block[4]:
            lock_acquire(out_cons_lock, 1)
            aie.dma_bd(out_0)
            lock_release(out_prod_lock, 1)
            aie.next_bd(block[5])
        with block[5]:
            lock_acquire(out_cons_lock, 1)
            aie.dma_bd(out_1)
            lock_release(out_prod_lock, 1)
            aie.next_bd(block[4])
        with block[6]:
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


def dory2_gdp_memtile(tile: tile_with_location, mctx: mlir_context):
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col
    INB = mctx.IN_BLK_BF16
    OUTB = mctx.OUT_BLK_BF16

    in_a = [aie.buffer(tile=mt, datatype=mctx.in_mem_ty, name=f"ina_{i}_{mt_row}_{mt_col}") for i in range(SLOTS)]
    in_b = [aie.buffer(tile=mt, datatype=mctx.in_mem_ty, name=f"inb_{i}_{mt_row}_{mt_col}") for i in range(SLOTS)]
    out_a = [aie.buffer(tile=mt, datatype=mctx.out_mem_ty, name=f"outa_{i}_{mt_row}_{mt_col}") for i in range(SLOTS)]
    out_b = [aie.buffer(tile=mt, datatype=mctx.out_mem_ty, name=f"outb_{i}_{mt_row}_{mt_col}") for i in range(SLOTS)]

    ina_p = aie.lock(mt, lock_id=0, init=SLOTS)
    ina_c0 = aie.lock(mt, lock_id=1, init=0)
    ina_c1 = aie.lock(mt, lock_id=2, init=0)

    inb_p = aie.lock(mt, lock_id=3, init=SLOTS)
    inb_c0 = aie.lock(mt, lock_id=4, init=0)
    inb_c1 = aie.lock(mt, lock_id=5, init=0)

    outa_p0 = aie.lock(mt, lock_id=6, init=SLOTS)
    outa_p1 = aie.lock(mt, lock_id=7, init=0)
    outa_c = aie.lock(mt, lock_id=8, init=0)

    outb_p0 = aie.lock(mt, lock_id=9, init=SLOTS)
    outb_p1 = aie.lock(mt, lock_id=10, init=0)
    outb_c = aie.lock(mt, lock_id=11, init=0)

    chains = [
        # Input pair A: shim S2MM 0 -> MM2S 0 (core 0) -> MM2S 1 (core 1)
        (aie.DMAChannelDir.S2MM, 0, [(b, 0, None, ina_p, ina_c0) for b in in_a]),
        (aie.DMAChannelDir.MM2S, 0, [(b, 0, INB, ina_c0, ina_c1) for b in in_a]),
        (aie.DMAChannelDir.MM2S, 1, [(b, INB, INB, ina_c1, ina_p) for b in in_a]),
        # Input pair B: shim S2MM 1 -> MM2S 2 (core 2) -> MM2S 3 (core 3)
        (aie.DMAChannelDir.S2MM, 1, [(b, 0, None, inb_p, inb_c0) for b in in_b]),
        (aie.DMAChannelDir.MM2S, 2, [(b, 0, INB, inb_c0, inb_c1) for b in in_b]),
        (aie.DMAChannelDir.MM2S, 3, [(b, INB, INB, inb_c1, inb_p) for b in in_b]),
        # Output pair A: S2MM 2 (core 0) -> S2MM 3 (core 1) -> MM2S 4 (shim 0)
        (aie.DMAChannelDir.S2MM, 2, [(b, 0, OUTB, outa_p0, outa_p1) for b in out_a]),
        (aie.DMAChannelDir.S2MM, 3, [(b, OUTB, OUTB, outa_p1, outa_c) for b in out_a]),
        (aie.DMAChannelDir.MM2S, 4, [(b, 0, None, outa_c, outa_p0) for b in out_a]),
        # Output pair B: S2MM 4 (core 2) -> S2MM 5 (core 3) -> MM2S 5 (shim 1)
        (aie.DMAChannelDir.S2MM, 4, [(b, 0, OUTB, outb_p0, outb_p1) for b in out_b]),
        (aie.DMAChannelDir.S2MM, 5, [(b, OUTB, OUTB, outb_p1, outb_c) for b in out_b]),
        (aie.DMAChannelDir.MM2S, 5, [(b, 0, None, outb_c, outb_p0) for b in out_b]),
    ]

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        _build_dma_chains(block, chains)


def dory2_gdp_column(CTs: List[tile_with_location], MT: tile_with_location,
                     IT: tile_with_location, mctx: mlir_context):
    dory2_gdp_memtile(MT, mctx)
    connect_dma(IT, MT, 0, 0)
    connect_dma(IT, MT, 1, 1)
    for i, core in enumerate(CTs):
        dory2_gdp_tile(core, mctx)
        connect_dma(MT, core, i, 0)
        connect_dma(core, MT, 0, i + 2)
    connect_dma(MT, IT, 4, 0)
    connect_dma(MT, IT, 5, 1)
