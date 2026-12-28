"""Per-row MBS GEMM (factors on): AITER's tuned config vs two fixed tilings, all Qwen3-8B shapes, us."""
import torch
from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4
import vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils as U
from bench_moe import graph_us

SHAPES = [(24576, 4096), (6144, 4096), (4096, 4096), (4096, 12288)]
TILES = {"A 128x128x512": (128, 128, 512), "B 256x128x256": (256, 128, 256)}

if __name__ == "__main__":
    torch.manual_seed(0)
    print(f"{'N':>6s} {'K':>6s} {'M':>6s} {'aiter':>8s} {'ours-aiter-cfg':>14s} " + " ".join(f"{k:>14s}" for k in TILES))
    for N, K in SHAPES:
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        wq, ws, wm = U.mbs_quantize(w, U.MBS_ROW, 16, True, grid="linear")
        for M in (128, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192, 16384):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            xq, xs, xm = U.mbs_quantize(x, U.MBS_ROW, 1, True)
            t_std = graph_us(lambda: gemm_afp4wfp4(xq, wq, xs, ws, torch.bfloat16))
            base = U._mbs_row_gemm_config(M, N, K // 2)
            t_def = graph_us(lambda: U.mbs_row_gemm(xq, xs, xm, wq, ws, wm, config=base))
            ts = []
            for bm, bn, bk in TILES.values():
                cfg = dict(base, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk, num_warps=8, num_stages=2,
                           GROUP_SIZE_M=4, NUM_KSPLIT=1, SPLITK_BLOCK_SIZE=K, matrix_instr_nonkdim=16, waves_per_eu=1)
                ts.append(graph_us(lambda: U.mbs_row_gemm(xq, xs, xm, wq, ws, wm, config=cfg)))
            print(f"{N:6d} {K:6d} {M:6d} {t_std:8.1f} {t_def:14.1f} " + " ".join(f"{t:14.1f}" for t in ts), flush=True)
