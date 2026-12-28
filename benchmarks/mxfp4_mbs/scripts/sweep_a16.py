"""Tile sweep for the few-row fused per-row MBS linear (exp_a16.a16_linear) on the Qwen3-8B and
Qwen3.5-35B-A3B dense shapes: phase 1 over BLOCK_N x BLOCK_K x stages, phase 2 around the best.
Prints the best configurations with the current two/three-kernel path (mbs_row_linear) and
standard MXFP4 (dynamic_mxfp4_quant + gemm_afp4wfp4), CUDA-graph us."""
import itertools
import sys

import torch
from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4
from aiter.ops.triton.quant import dynamic_mxfp4_quant
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW, mbs_quantize, mbs_row_linear)
from bench_moe import graph_us
from exp_a16 import a16_linear

SHAPES = {
    "q3_qkv": (6144, 4096), "q3_o": (4096, 4096), "q3_gate_up": (24576, 4096), "q3_down": (4096, 12288),
    "q35_qkvz": (12288, 2048), "q35_attn_qkv": (9216, 2048), "q35_o": (2048, 4096),
    "q35_se_gate_up": (1024, 2048), "q35_se_down": (2048, 512), "q35_ba": (64, 2048),
}


def timed(fn):
    try:
        return graph_us(fn)
    except Exception:  # noqa: BLE001
        return float("inf")


if __name__ == "__main__":
    torch.manual_seed(0)
    Ms = [int(m) for m in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 4, 8]
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(SHAPES)
    for name in names:
        N, K = SHAPES[name]
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        wq, ws, wm = mbs_quantize(w, MBS_ROW, 16, True, grid="linear")
        pq, ps, _ = mbs_quantize(w, MBS_ROW, 1, False)
        for M in Ms:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            res = {}
            for bn, bk, st in itertools.product((16, 32, 64), (512, 1024, 2048, 4096), (2, 3, 4)):
                if bk > max(512, 2 * K) or M * bk > 16384:
                    continue
                cfg = (bn, bk, 4, st, 2, ".cg")
                res[cfg] = timed(lambda: a16_linear(x, wq, ws, wm, bn=bn, bk=bk, warps=4, stages=st,
                                                    wpe=2, cm=".cg"))
            bn, bk, _, st, _, _ = min(res, key=res.get)
            for warps, wpe, cm in itertools.product((4, 8), (1, 2), (".cg", None)):
                cfg = (bn, bk, warps, st, wpe, cm)
                if cfg not in res:
                    res[cfg] = timed(lambda: a16_linear(x, wq, ws, wm, bn=bn, bk=bk, warps=warps,
                                                        stages=st, wpe=wpe, cm=cm))
            best = sorted(res.items(), key=lambda kv: kv[1])[:3]
            cur = timed(lambda: mbs_row_linear(x, wq, ws, wm))

            def std():
                xq, xs = dynamic_mxfp4_quant(x)
                return gemm_afp4wfp4(xq, pq, xs, ps, torch.bfloat16)

            t_std = timed(std)
            top = "  ".join(f"{t:5.1f}{c}" for c, t in best)
            print(f"{name:15s} N={N:<6d} K={K:<6d} M={M:<2d} std={t_std:5.1f} cur={cur:5.1f} | {top}",
                  flush=True)
