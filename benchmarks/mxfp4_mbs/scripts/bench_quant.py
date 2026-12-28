"""Activation quantization time (us, CUDA graph): AITER's dynamic_mxfp4_quant (standard MXFP4) vs the
per-row MBS quantizer, two-pass (amax, then convert) and single-pass, with the single-pass block
sizes swept."""
import torch
from aiter.ops.triton.quant import dynamic_mxfp4_quant
import vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils as U
from bench_moe import graph_us

if __name__ == "__main__":
    print(f"{'K':>6s} {'M':>5s} {'aiter':>6s} {'2pass':>6s} {'1pass':>6s} | 1pass block_m/warps sweep")
    for K in (2048, 4096, 12288):
        for M in (1, 16, 128, 1024, 4096, 8192):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            q = torch.empty(M, K // 2, dtype=torch.uint8, device="cuda")
            s = torch.empty(M, K // 32, dtype=torch.uint8, device="cuda")
            m = torch.empty(M, 1, dtype=torch.uint8, device="cuda")
            t_aiter = graph_us(lambda: dynamic_mxfp4_quant(x))
            t_1 = graph_us(lambda: U.mbs_quantize(x, U.MBS_ROW, 1, True))
            saved, U._ROW_1PASS_MAX_K = U._ROW_1PASS_MAX_K, 0
            t_2 = graph_us(lambda: U.mbs_quantize(x, U.MBS_ROW, 1, True))
            U._ROW_1PASS_MAX_K = saved
            sweep = []
            kp = 1 << (K - 1).bit_length()
            for bm in (1, 2, 4, 8, 16):
                if bm * kp > 32768:
                    continue
                for nw in (4, 8):
                    t = graph_us(lambda: U._mbs_quantize_row_1pass(x, q, s, m, bm, nw))
                    sweep.append(f"{bm}/{nw}:{t:.1f}")
            print(f"{K:6d} {M:5d} {t_aiter:6.1f} {t_2:6.1f} {t_1:6.1f} | " + " ".join(sweep), flush=True)
