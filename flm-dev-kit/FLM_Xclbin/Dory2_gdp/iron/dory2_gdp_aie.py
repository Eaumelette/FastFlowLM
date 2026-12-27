# Copyright (c) 2026 dory2-flm contributors.
# Dory 2.0 4B Gated DeltaProduct (GDP) AIE2P kernel: HK=8, HV=96, SV=32, SK=64, M_HH=3.

import numpy as np
from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import generate_tile_map, mlir_context
from dory2_gdp_col import dory2_gdp_column


def top():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    IN_BLK_BF16 = 768   # 1536 B
    OUT_BLK_BF16 = 192  # 384 B (96 floats = 3 heads x 32)

    bf16_dt = np.dtype[bfloat16]
    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)
            mctx = mlir_context()
            mctx.data_ty("in_ty", (IN_BLK_BF16, 1), bf16_dt)
            mctx.data_ty("out_ty", (OUT_BLK_BF16, 1), bf16_dt)
            mctx.data_ty("s_ty", (3 * 64 * 32, 1), np.dtype[np.float32])
            mctx.data_ty("in_mem_ty", (IN_BLK_BF16 * 2, 1), bf16_dt)
            mctx.data_ty("out_mem_ty", (OUT_BLK_BF16 * 2, 1), bf16_dt)
            mctx.parameter("IN_BLK_BF16", IN_BLK_BF16)
            mctx.parameter("OUT_BLK_BF16", OUT_BLK_BF16)
            mctx.func("dory2_gdp", [mctx.out_ty, mctx.out_ty, mctx.in_ty, mctx.in_ty, mctx.s_ty])
            for c in range(total_cols):
                col_cores = [CT[r][c] for r in range(total_rows)]
                dory2_gdp_column(col_cores, MT[c], IT[c], mctx)
        print(ctx.module)


if __name__ == "__main__":
    top()
