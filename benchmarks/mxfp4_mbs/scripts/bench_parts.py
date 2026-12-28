"""Pieces of the fused MXFP4(-MBS) MoE: activation quantization and the two grouped GEMMs (us)."""
import sys, time, torch
sys.path.insert(0, "/tmp/mbs_ams")
from bench_moe import graph_us
from vllm.model_executor.layers.fused_moe.experts.mxfp4_mbs_moe import (
    get_mxfp4_mbs_moe_config, invoke_mxfp4_mbs_moe_gemm, quantize_moe_weight_mxfp4_mbs)
from vllm.model_executor.layers.fused_moe.fused_moe import _prepare_expert_assignment
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import MBS_ROW, mbs_quantize
E, H, I, top_k = 128, 6144, 768, 4
torch.manual_seed(0)
w13 = (torch.randn(E, 2 * I, H, device="cuda") * 0.02).to(torch.bfloat16)
variants = {"plain": (128, False, False), "mb128": (128, True, True), "row": (MBS_ROW, True, True)}
W = {k: quantize_moe_weight_mxfp4_mbs(w13, mb, 16, wm) for k, (mb, am, wm) in variants.items()}
print(f"{'T':>5s} | quant x [T,{H}]: " + " ".join(f"{k:>6s}" for k in variants) + f" | quant [T*{top_k},{I}]: " + " ".join(f"{k:>6s}" for k in variants) + " | GEMM1: " + " ".join(f"{k:>6s}" for k in variants))
for T in (1, 16, 64, 256, 1024):
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    h = torch.randn(T * top_k, I, device="cuda", dtype=torch.bfloat16)
    ti = torch.stack([torch.randperm(E, device="cuda")[:top_k] for _ in range(T)]).to(torch.int32)
    q1 = {k: graph_us(lambda: mbs_quantize(x, mb=mb, ncand=1, use_mbs=am)) for k, (mb, am, wm) in variants.items()}
    q2 = {k: graph_us(lambda: mbs_quantize(h, mb=mb, ncand=1, use_mbs=am)) for k, (mb, am, wm) in variants.items()}
    g1 = {}
    for k, (mb, am, wm) in variants.items():
        cfg = get_mxfp4_mbs_moe_config(T, mb)
        sid, eid, npp = _prepare_expert_assignment(ti, {"BLOCK_SIZE_M": cfg["BLOCK_M"]}, T, top_k, E, None)
        a_q, a_s, a_m = mbs_quantize(x, mb=mb, ncand=1, use_mbs=am)
        c = torch.empty(T * top_k, 2 * I, device="cuda", dtype=torch.bfloat16)
        g1[k] = graph_us(lambda: invoke_mxfp4_mbs_moe_gemm(a_q, a_s, a_m, W[k], c, None, sid, eid, npp, top_k, T * top_k, mb, cfg))
    print(f"{T:5d} | " + " ".join(f"{q1[k]:6.1f}" for k in variants) + "      | " + " ".join(f"{q2[k]:6.1f}" for k in variants) + "      | " + " ".join(f"{g1[k]:6.1f}" for k in variants), flush=True)
