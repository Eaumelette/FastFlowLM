# Copyright (c) 2026 dory2-flm contributors.
# 8-token batched Q4_K MVM xclbin for Dory 2.0 4B (16 shim MM2S channels, X_SPLIT=1, ZERO RTP).

import numpy as np
from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import generate_tile_map, mlir_context
from dory2_mvm8_col import mvm8_column, W_PKT_ID


def top():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    MODEL_DIM = 3072
    W_BLOCK_BF16 = 2368  # 4736 B = 1 q4k_block_t (exact same layout as dory2_mvm_q4k)
    Y_CORE = 256
    # 64 B header (hdr[0] = rounds) + x tiles (27648 B) + group sum tiles (864 B), padded to 64 B
    XH_BYTES = (64 + (MODEL_DIM // 8 + MODEL_DIM // 256) * 72 + 63) // 64 * 64
    XB_BF16 = XH_BYTES // 2  # 14304 bf16 (28608 B)

    bf16_dt = np.dtype[bfloat16]
    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)
            mctx = mlir_context()
            mctx.data_ty("x_ty", (XB_BF16, 1), bf16_dt)
            mctx.data_ty("w_ty", (W_BLOCK_BF16, 1), bf16_dt)
            mctx.data_ty("y_ty", (Y_CORE, 1), bf16_dt)
            mctx.data_ty("w_mem_ty", (W_BLOCK_BF16 * 2, 1), bf16_dt)
            mctx.data_ty("y_mem_ty", (Y_CORE * total_rows, 1), bf16_dt)
            mctx.parameter("W_BLOCK_SIZE", W_BLOCK_BF16)
            mctx.parameter("Y_CORE", Y_CORE)
            mctx.func("dory2_mvm8_q4k", [mctx.y_ty, mctx.y_ty, mctx.w_ty, mctx.w_ty, mctx.x_ty, mctx.x_ty])
            for c in range(total_cols):
                col_cores = [CT[r][c] for r in range(total_rows)]
                mvm8_column(col_cores, MT[c], IT[c], IT[0], mctx, w_pkt_id=(W_PKT_ID if c == 0 else -1))
        print(ctx.module)


if __name__ == "__main__":
    top()
