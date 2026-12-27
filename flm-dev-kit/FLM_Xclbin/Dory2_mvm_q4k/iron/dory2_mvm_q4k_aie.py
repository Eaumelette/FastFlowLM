# Copyright (c) 2026 dory2-flm contributors.
# Zero-padding Q4_K M=1 MVM xclbin for Dory 2.0 4B (16 shim MM2S channels, zero RTP).

import numpy as np
from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import generate_tile_map, mlir_context
from dory2_q4k_col import dory2_q4k_column, W_PKT_ID


def top():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    Q4NX_ROW_BLOCK_SIZE = 32
    DIN_PLUS_HDR = 3072 + 32  # 64 B header (hdr[0] = rounds) + 3072 bf16 x
    W_BLOCK_BF16 = 2368       # 4736 B = 1 q4k_block_t (zero padding)

    bf16_dt = np.dtype[bfloat16]
    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)
            mctx = mlir_context()
            mctx.data_ty("x_ty", (DIN_PLUS_HDR, 1), bf16_dt)
            mctx.data_ty("w_ty", (W_BLOCK_BF16, 1), bf16_dt)
            mctx.data_ty("y_ty", (Q4NX_ROW_BLOCK_SIZE, 1), bf16_dt)
            mctx.data_ty("w_mem_ty", (W_BLOCK_BF16 * 2, 1), bf16_dt)
            mctx.data_ty("y_mem_ty", (Q4NX_ROW_BLOCK_SIZE * total_rows, 1), bf16_dt)
            mctx.parameter("W_BLOCK_SIZE", W_BLOCK_BF16)
            mctx.parameter("Q4NX_ROW_BLOCK_SIZE", Q4NX_ROW_BLOCK_SIZE)
            mctx.func("dory2_mvm_q4k", [mctx.y_ty, mctx.y_ty, mctx.w_ty, mctx.w_ty, mctx.x_ty])
            for c in range(total_cols):
                col_cores = [CT[r][c] for r in range(total_rows)]
                dory2_q4k_column(col_cores, MT[c], IT[c], IT[0], mctx, w_pkt_id=(W_PKT_ID if c == 0 else -1))
        print(ctx.module)


if __name__ == "__main__":
    top()
