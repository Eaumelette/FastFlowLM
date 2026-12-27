# Copyright (c) 2026 dory2-flm contributors.
# Runtime-configurable mixed Q4_1 / Q8_0 M=1 MVM xclbin for Dory 2.0 4B.
# Uses 16 shim MM2S weight channels (2/col) and exact same 10240 B unit layout as prefill.xclbin.

import numpy as np
from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import generate_tile_map, mlir_context
from dory2_mvm_col import dory2_mvm_column, W_PKT_ID


def dory2_mvm_mix_top():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    Q4NX_ROW_BLOCK_SIZE = 32
    MAX_DIN = 12288       # Covers both Din=3072 (H/VD) and Din=12288 (FF)
    W_UNIT_BF16 = 5120    # 10240 B = 1 mix_unit_t (2 Q4_1 blocks or 1 Q8_0 block + pad)

    w_dtype = np.dtype[bfloat16]
    x_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[bfloat16]
    rtp_dtype = np.dtype[np.int32]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            mctx.data_ty("x_ty", (MAX_DIN, 1), x_dtype)
            mctx.data_ty("w_ty", (W_UNIT_BF16, 1), w_dtype)
            mctx.data_ty("y_ty", (Q4NX_ROW_BLOCK_SIZE, 1), y_dtype)
            mctx.data_ty("w_mem_ty", (W_UNIT_BF16 * 2, 1), w_dtype)
            mctx.data_ty("y_mem_ty", (Q4NX_ROW_BLOCK_SIZE * total_rows, 1), y_dtype)
            rtp_ty = mctx.data_ty("rtp_ty", (16,), rtp_dtype)

            mctx.parameter("W_BLOCK_SIZE", W_UNIT_BF16)
            mctx.parameter("Q4NX_ROW_BLOCK_SIZE", Q4NX_ROW_BLOCK_SIZE)

            mctx.func("dory2_mvm", [mctx.y_ty, mctx.y_ty, mctx.w_ty, mctx.w_ty, mctx.x_ty, rtp_ty])

            for r in range(total_rows):
                for c in range(total_cols):
                    tile_rc = CT[r][c]
                    mctx.buffer(f"rtp_cfg_{tile_rc.row}_{tile_rc.col}", tile_rc, rtp_ty, use_write_rtp=True)

            for c in range(total_cols):
                col_cores = [CT[r][c] for r in range(total_rows)]
                dory2_mvm_column(
                    col_cores, MT[c], IT[c], IT[0], mctx,
                    w_pkt_id=(W_PKT_ID if c == 0 else -1),
                )

        print(ctx.module)


if __name__ == "__main__":
    dory2_mvm_mix_top()
