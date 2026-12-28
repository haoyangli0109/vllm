"""Experiment: does the one-kernel few-row MBS linear stop a CUDA graph from overlapping the shared
expert (side stream) with the routed experts, as in Qwen3.5 batch-1 decode? 40 layers of
norm-like kernel -> fork: side stream gate_up linear -> silu*mul -> down linear -> gate GEMV -> sigmoid
-> mul; main stream router GEMV -> softmax/topk -> two MXFP4 MBS linears standing in for the MoE
-> join (add). Replays the graph and reports us per layer for each shared-expert variant, and with
`prof` the start of the routed chain relative to the shared chain. Not faithful to the model: the
routed chain here forks again (the MoE stand-ins do not wait for topk), so HIP schedules other
segments; the root cause was settled on the model itself (run_b1.sh, run_diag_graph.sh).
  python exp_fork.py [variant,...] [prof]"""
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from vllm.model_executor.layers.quantization.utils import mxfp4_mbs_utils as U

H, I, LAYERS = 2048, 512, 40


def mbs_weights(n, k):
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    return U.mbs_quantize(w, U.MBS_ROW, 16, True, grid="linear")


def two_kernel(x, w):
    xq, xs, xm = U.mbs_quantize(x, U.MBS_ROW, 1, True)
    return U.mbs_row_gemm(xq, xs, xm, *w, None, x.dtype)


def fused(x, w):
    return U.mbs_row_linear_a16(x, *w, None, True)


VARIANTS = {
    "two": (two_kernel, two_kernel),
    "fused": (fused, fused),
    "fused_gu": (fused, two_kernel),
    "fused_down": (two_kernel, fused),
    "bf16": (None, None),
}


def build(variant, layers, x0):
    gu_fn, down_fn = VARIANTS[variant]
    side = torch.cuda.Stream()
    evs = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(layers)]

    def step():
        h = x0
        for i in range(layers):
            L = layers_w[i]
            h = F.rms_norm(h, (H,), L["norm"])
            e_in, e_out = evs[i]
            e_in.record()
            with torch.cuda.stream(side):
                e_in.wait(side)
                if gu_fn is None:
                    a = F.linear(h, L["gu16"])
                    s = F.silu(a[:, :I]) * a[:, I:]
                    y = F.linear(s, L["down16"])
                else:
                    a = gu_fn(h, L["gu"])
                    s = F.silu(a[:, :I]) * a[:, I:]
                    y = down_fn(s, L["down"])
                y = torch.sigmoid(F.linear(h, L["sgate"])) * y
                e_out.record(side)
            logits = F.linear(h, L["router"])
            tw, ti = torch.topk(torch.softmax(logits.float(), -1), 8, dim=-1)
            r = two_kernel(h, L["moe1"])
            r = two_kernel(F.silu(r[:, :8 * I]) * r[:, 8 * I:], L["moe2"]) * tw[:, :1].to(r.dtype)
            torch.cuda.current_stream().wait_event(e_out)
            h = h + r + y
        return h

    return step


if __name__ == "__main__":
    torch.manual_seed(0)
    args = [a for a in sys.argv[1:] if a != "prof"]
    variants = args[0].split(",") if args else list(VARIANTS)
    layers_w = []
    for _ in range(LAYERS):
        layers_w.append({
            "norm": torch.ones(H, device="cuda", dtype=torch.bfloat16),
            "gu": mbs_weights(2 * I, H), "down": mbs_weights(H, I),
            "gu16": (torch.randn(2 * I, H, device="cuda") * 0.02).to(torch.bfloat16),
            "down16": (torch.randn(H, I, device="cuda") * 0.02).to(torch.bfloat16),
            "sgate": (torch.randn(1, H, device="cuda") * 0.02).to(torch.bfloat16),
            "router": (torch.randn(256, H, device="cuda") * 0.02).to(torch.bfloat16),
            "moe1": mbs_weights(8 * 2 * I, H), "moe2": mbs_weights(H, 8 * I),
        })
    x0 = torch.randn(1, H, device="cuda", dtype=torch.bfloat16)
    for v in variants:
        step = build(v, LAYERS, x0)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                step()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            step()
        torch.cuda.synchronize()
        ts = []
        for _ in range(20):
            t = time.perf_counter()
            g.replay()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        print(f"{v:11s} {statistics.median(ts) / LAYERS * 1e6:7.1f} us per layer", flush=True)
        if "prof" in sys.argv[1:]:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                g.replay()
                torch.cuda.synchronize()
            p.export_chrome_trace(f"/tmp/mbs_ams/prof/exp_fork_{v}.json")
        del g
