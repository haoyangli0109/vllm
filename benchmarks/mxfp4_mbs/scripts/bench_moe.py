"""Fused MXFP4(-MBS) MoE: plain MXFP4 vs macro block 128 vs per-row factors (us, CUDA graph)."""
import sys, time, torch
from vllm.model_executor.layers.fused_moe.experts.mxfp4_mbs_moe import fused_experts_mxfp4_mbs, quantize_moe_weight_mxfp4_mbs
from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig, MoEActivation
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import MBS_ROW, mbs_quantize

def graph_us(fn, n=20):
    s, g = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        for _ in range(3): fn()
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            for _ in range(n): fn()
    torch.cuda.synchronize(); best = 1e9
    for _ in range(5):
        torch.cuda.synchronize(); t = time.perf_counter(); g.replay(); torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / n)
    return best * 1e6

if __name__ == "__main__":
    shapes = {"minimax_tp4": (128, 6144, 768, 4), "qwen38_ep2": (256, 2560, 640, 5), "qwen35_tp1": (256, 2048, 512, 8)}
    name = sys.argv[1]
    E, H, I, top_k = shapes[name]
    torch.manual_seed(0)
    dev, dt = "cuda", torch.bfloat16
    w13 = (torch.randn(E, 2 * I, H, device=dev) * 0.02).to(dt)
    w2 = (torch.randn(E, H, I, device=dev) * 0.02).to(dt)
    variants = {"plain": (128, False, False), "plain_row": (MBS_ROW, False, False), "mb128": (128, True, True), "row": (MBS_ROW, True, True), "row_a": (MBS_ROW, True, False)}
    W = {k: (quantize_moe_weight_mxfp4_mbs(w13, mb, 16, wm), quantize_moe_weight_mxfp4_mbs(w2, mb, 16, wm)) for k, (mb, am, wm) in variants.items()}
    del w13, w2
    act = MoEActivation.SILU
    cfg = ApplyMoEActivationConfig()
    print(f"{name}: E={E} H={H} I={I} top_k={top_k}; us per MoE layer (both GEMMs + both activation quantizations)")
    print(f"{'T':>6s} " + " ".join(f"{k:>8s}" for k in variants) + "   row/mb128  row/plain_row")
    for T in (1, 16, 64, 256, 1024, 4096):
        x = torch.randn(T, H, device=dev, dtype=dt)
        logits = torch.randn(T, E, device=dev)
        tw, ti = torch.topk(torch.softmax(logits, -1), top_k, dim=-1)
        tw = (tw / tw.sum(-1, keepdim=True)); ti = ti.to(torch.int32)
        out = torch.empty_like(x)
        res = {}
        for k, (mb, am, wm) in variants.items():
            W1, W2 = W[k]
            res[k] = graph_us(lambda: fused_experts_mxfp4_mbs(x, W1, W2, tw, ti, act, cfg, mb=mb, act_mbs=am, output=out))
        print(f"{T:6d} " + " ".join(f"{res[k]:8.1f}" for k in variants) + f"   {res['row']/res['mb128']:8.2f}  {res['row']/res['plain_row']:8.2f}", flush=True)
