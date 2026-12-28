"""Linear layer time (us, CUDA graph) on the Qwen3-8B (default) or Qwen3.5-35B-A3B (`q35`) dense
shapes, controlled: plain MXFP4 W4A4 and per-row MBS W4A4 through the same Triton kernels
(mbs_row_linear; plain keeps every factor at 1, as VLLM_MXFP4_MBS_UNIT_FACTORS=1 runs it), BF16
for reference. path: one kernel (x quantized inside the GEMM, a few rows) or two (quantization +
GEMM); the two steps are also timed separately for both (q_* / g_*). AMS runs the MBS kernels
with other weight factors, so its time is the MBS time."""
import sys

import torch
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW, _mbs_row_a16_config, mbs_quantize, mbs_recip, mbs_row_gemm, mbs_row_linear)
from bench_moe import graph_us

SHAPES = {"qkv_proj": (6144, 4096), "o_proj": (4096, 4096), "gate_up_proj": (24576, 4096), "down_proj": (4096, 12288)}
SHAPES_Q35 = {"in_proj_qkvz": (12288, 2048), "attn_qkv_proj": (9216, 2048), "o_proj": (2048, 4096),
              "shared_gate_up": (1024, 2048), "shared_down": (2048, 512)}
MS = (1, 2, 4, 8, 16, 32, 64, 128, 1024, 4096, 8192)

if __name__ == "__main__":
    torch.manual_seed(0)
    shapes = SHAPES_Q35 if "q35" in sys.argv[1:] else SHAPES
    print(f"{'layer':14s} {'M':>5s} {'bf16':>7s} {'plain':>7s} {'mbs':>7s} {'mbs/pl':>7s} {'path':>6s} | "
          f"{'q_plain':>7s} {'q_mbs':>6s} {'g_plain':>7s} {'g_mbs':>7s}")
    for name, (N, K) in shapes.items():
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        wq, ws, wm = mbs_quantize(w, MBS_ROW, 16, True, grid="linear")
        wr = mbs_recip(wm)  # what the linear method passes
        pq, ps, _ = mbs_quantize(w, MBS_ROW, 1, False)
        for M in MS:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            t_bf16 = graph_us(lambda: torch.nn.functional.linear(x, w))
            t_plain = graph_us(lambda: mbs_row_linear(x, pq, ps, None, act_mbs=False))
            t_mbs = graph_us(lambda: mbs_row_linear(x, wq, ws, wr))
            path = "1 krn" if _mbs_row_a16_config(M, N, K) is not None else "2 krn"
            xq0, xs0, _ = mbs_quantize(x, MBS_ROW, 1, False)
            xq, xs, xm = mbs_quantize(x, MBS_ROW, 1, True, recip=True)
            q_plain = graph_us(lambda: mbs_quantize(x, MBS_ROW, 1, False))
            q_mbs = graph_us(lambda: mbs_quantize(x, MBS_ROW, 1, True, recip=True))
            g_plain = graph_us(lambda: mbs_row_gemm(xq0, xs0, None, pq, ps, None))
            g_mbs = graph_us(lambda: mbs_row_gemm(xq, xs, xm, wq, ws, wr))
            print(f"{name:14s} {M:5d} {t_bf16:7.1f} {t_plain:7.1f} {t_mbs:7.1f} {t_mbs / t_plain:7.2f} {path:>6s} | "
                  f"{q_plain:7.1f} {q_mbs:6.1f} {g_plain:7.1f} {g_mbs:7.1f}", flush=True)
