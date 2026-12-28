"""Sweep tile configs of the per-row MBS GEMM (factors on) against AITER's MXFP4 GEMM (us, CUDA graph)."""
import itertools, sys, torch
from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4
import vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils as U
from bench_moe import graph_us

SHAPES = [(24576, 4096), (6144, 4096), (4096, 4096), (4096, 12288)]
MS = [int(m) for m in sys.argv[1:]] or [1024, 4096, 8192]

if __name__ == "__main__":
    torch.manual_seed(0)
    for N, K in SHAPES:
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        wq, ws, wm = U.mbs_quantize(w, U.MBS_ROW, 16, True, grid="linear")
        for M in MS:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            xq, xs, xm = U.mbs_quantize(x, U.MBS_ROW, 1, True)
            t_std = graph_us(lambda: gemm_afp4wfp4(xq, wq, xs, ws, torch.bfloat16))
            base = U._mbs_row_gemm_config(M, N, K // 2)
            t_def = graph_us(lambda: U.mbs_row_gemm(xq, xs, xm, wq, ws, wm))
            res = []
            for bm, bn, bk, nw, ns, gm in itertools.product((128, 256), (128, 256), (256, 512), (4, 8), (2, 3), (1, 4)):
                if bm * bn > 256 * 256 or (bm * bn == 256 * 256 and bk == 512):
                    continue
                cfg = dict(base, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk, num_warps=nw,
                           num_stages=ns, GROUP_SIZE_M=gm, NUM_KSPLIT=1, SPLITK_BLOCK_SIZE=K,
                           matrix_instr_nonkdim=16 if min(bm, bn) < 256 else 32, waves_per_eu=1)
                try:
                    t = graph_us(lambda: U.mbs_row_gemm(xq, xs, xm, wq, ws, wm, config=cfg))
                except Exception as e:
                    continue
                res.append((t, f"{bm}x{bn}x{bk} w{nw} s{ns} g{gm}"))
            res.sort()
            best = " | ".join(f"{t:.1f} {name}" for t, name in res[:3])
            print(f"N={N} K={K} M={M}: aiter {t_std:.1f}  ours-default {t_def:.1f}  best: {best}", flush=True)
