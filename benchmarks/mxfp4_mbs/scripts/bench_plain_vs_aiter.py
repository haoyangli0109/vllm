"""Plain MXFP4 W4A4 linear layer (us, CUDA graph): our Triton kernels with every factor 1
(mbs_row_linear, as VLLM_MXFP4_MBS_UNIT_FACTORS=1 runs it) against AITER's default Triton path
(dynamic_mxfp4_quant + gemm_afp4wfp4, as nho2's native `mxfp4` linear method runs it), on the
Qwen3-8B (default) or Qwen3.5-35B-A3B (`q35`) dense shapes. Both quantize to the same MXFP4
encoding; `same` is the fraction of identical bf16 outputs and `maxrel` the largest difference
relative to the output's absolute maximum."""
import sys

import torch
from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4
from aiter.ops.triton.quant import dynamic_mxfp4_quant
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW, _mbs_row_a16_config, mbs_quantize, mbs_row_linear)
from bench_linear import MS, SHAPES, SHAPES_Q35
from bench_moe import graph_us

if __name__ == "__main__":
    torch.manual_seed(0)
    shapes = SHAPES_Q35 if "q35" in sys.argv[1:] else SHAPES
    print(f"{'layer':14s} {'M':>5s} {'ours':>7s} {'aiter':>7s} {'aiter/ours':>10s} {'path':>6s} | {'same':>6s} {'maxrel':>8s}")
    for name, (N, K) in shapes.items():
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        pq, ps, _ = mbs_quantize(w, MBS_ROW, 1, False)
        for M in MS:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

            def ours():
                return mbs_row_linear(x, pq, ps, None, act_mbs=False)

            def aiter():
                xq, xs = dynamic_mxfp4_quant(x)
                return gemm_afp4wfp4(xq, pq, xs, ps, torch.bfloat16)

            a, b = ours(), aiter()
            same = (a == b).float().mean().item()
            maxrel = ((a.float() - b.float()).abs().max() / a.float().abs().max()).item()
            t_ours, t_aiter = graph_us(ours), graph_us(aiter)
            path = "1 krn" if _mbs_row_a16_config(M, N, K) is not None else "2 krn"
            print(f"{name:14s} {M:5d} {t_ours:7.1f} {t_aiter:7.1f} {t_aiter / t_ours:10.2f} {path:>6s} | "
                  f"{same:6.3f} {maxrel:8.1e}", flush=True)
