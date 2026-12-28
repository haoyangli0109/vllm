"""Few-row fused per-row MBS linear (mbs_row_linear_a16) on the Qwen3-8B / Qwen3.5 dense shapes:
the configuration rule (_mbs_row_a16_config) against the best of a BLOCK_N x BLOCK_K x stages
grid, and the unfused path (mbs_quantize + mbs_row_gemm) and standard MXFP4, CUDA-graph us."""
import itertools
import sys

import torch
from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4
from aiter.ops.triton.quant import dynamic_mxfp4_quant
from vllm.model_executor.layers.quantization.utils import mxfp4_mbs_utils as U
from bench_moe import graph_us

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


def cfg(bn, bk, st):
    return {"BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "num_warps": 4, "num_stages": st,
            "waves_per_eu": 2, "cache_modifier": None}


if __name__ == "__main__":
    torch.manual_seed(0)
    Ms = [int(m) for m in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 4, 8]
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(SHAPES)
    for name in names:
        N, K = SHAPES[name]
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        wq, ws, wm = U.mbs_quantize(w, U.MBS_ROW, 16, True, grid="linear")
        pq, ps, _ = U.mbs_quantize(w, U.MBS_ROW, 1, False)
        for M in Ms:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            res = {}
            for bn, bk, st in itertools.product((16, 32, 64), (512, 1024, 2048), (2, 3)):
                if bk > max(512, 2 * K) or min(16, M) * bk > 16384:
                    continue
                res[(bn, bk, st)] = timed(lambda: U.mbs_row_linear_a16(x, wq, ws, wm, config=cfg(bn, bk, st)))
            rule = U._mbs_row_a16_config(M, N, K)
            t_rule = (timed(lambda: U.mbs_row_linear_a16(x, wq, ws, wm, config=rule))
                      if rule is not None else float("nan"))
            rule_key = (rule["BLOCK_SIZE_N"], rule["BLOCK_SIZE_K"], rule["num_stages"]) if rule else None

            def unfused():
                xq, xs, xm = U.mbs_quantize(x, U.MBS_ROW, 1, True)
                return U.mbs_row_gemm(xq, xs, xm, wq, ws, wm, None, x.dtype)

            def std():
                xq, xs = dynamic_mxfp4_quant(x)
                return gemm_afp4wfp4(xq, pq, xs, ps, torch.bfloat16)

            best = sorted(res.items(), key=lambda kv: kv[1])[:3]
            top = "  ".join(f"{t:5.1f}{c}" for c, t in best)
            print(f"{name:15s} N={N:<6d} K={K:<6d} M={M:<3d} std={timed(std):5.1f} unfused={timed(unfused):5.1f} "
                  f"rule={t_rule:5.1f}{rule_key} | {top}", flush=True)
