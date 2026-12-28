"""Per-row MBS MoE on Qwen3.5-35B-A3B TP1 shapes (E=256, H=2048, I=512, top-8): time of each step of
fused_experts_mxfp4_mbs (us, CUDA graph) and a tile sweep of the two GEMMs.
  python bench_moe_parts.py [T ...]"""
import itertools, sys, torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig, MoEActivation, apply_moe_activation
from vllm.model_executor.layers.fused_moe.experts.mxfp4_mbs_moe import (
    fused_experts_mxfp4_mbs, get_mxfp4_mbs_moe_config, invoke_mxfp4_mbs_moe_gemm, quantize_moe_weight_mxfp4_mbs)
from vllm.model_executor.layers.fused_moe.fused_moe import _prepare_expert_assignment
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import MBS_ROW, mbs_quantize
from bench_moe import graph_us

E, H, I, TOPK = 256, 2048, 512, 8

if __name__ == "__main__":
    torch.manual_seed(0)
    dev, dt = "cuda", torch.bfloat16
    w1 = quantize_moe_weight_mxfp4_mbs((torch.randn(E, 2 * I, H, device=dev) * 0.02).to(dt), MBS_ROW, 16, True)
    w2 = quantize_moe_weight_mxfp4_mbs((torch.randn(E, H, I, device=dev) * 0.02).to(dt), MBS_ROW, 16, True)
    act, acfg = MoEActivation.SILU, ApplyMoEActivationConfig()
    for T in [int(t) for t in sys.argv[1:]] or [16, 128, 1024, 16384]:
        x = torch.randn(T, H, device=dev, dtype=dt)
        tw, ti = torch.topk(torch.softmax(torch.randn(T, E, device=dev), -1), TOPK, dim=-1)
        tw, ti = tw / tw.sum(-1, keepdim=True), ti.to(torch.int32)
        out = torch.empty_like(x)
        cfg = get_mxfp4_mbs_moe_config(T, MBS_ROW)
        sid, eid, npp = _prepare_expert_assignment(ti, {"BLOCK_SIZE_M": cfg["BLOCK_M"]}, T, TOPK, E, None)
        c1 = torch.empty(T * TOPK, 2 * I, device=dev, dtype=dt)
        c2 = torch.empty(T * TOPK, I, device=dev, dtype=dt)
        c3 = torch.empty(T, TOPK, H, device=dev, dtype=dt)
        a = mbs_quantize(x, MBS_ROW, 1, True)
        apply_moe_activation(act, c2, c1, activation_config=acfg)
        a2 = mbs_quantize(c2, MBS_ROW, 1, True)
        twf = tw.to(torch.float32).view(-1)
        parts = {
            "total": lambda: fused_experts_mxfp4_mbs(x, w1, w2, tw, ti, act, acfg, mb=MBS_ROW, act_mbs=True, output=out),
            "align": lambda: _prepare_expert_assignment(ti, {"BLOCK_SIZE_M": cfg["BLOCK_M"]}, T, TOPK, E, None),
            "quant1": lambda: mbs_quantize(x, MBS_ROW, 1, True),
            "gemm1": lambda: invoke_mxfp4_mbs_moe_gemm(*a, w1, c1, None, sid, eid, npp, TOPK, T * TOPK, MBS_ROW, cfg),
            "act": lambda: apply_moe_activation(act, c2, c1, activation_config=acfg),
            "quant2": lambda: mbs_quantize(c2, MBS_ROW, 1, True),
            "gemm2": lambda: invoke_mxfp4_mbs_moe_gemm(*a2, w2, c3.view(T * TOPK, H), twf, sid, eid, npp, 1, T * TOPK, MBS_ROW, cfg),
            "sum": lambda: ops.moe_sum(c3, out),
        }
        print(f"T={T} default cfg {cfg}")
        print("  " + "  ".join(f"{k} {graph_us(f):.1f}" for k, f in parts.items()), flush=True)
        for gname in ("gemm1", "gemm2"):
            res = []
            for bm, bn, bk, nw, gm in itertools.product((16, 32, 64, 128), (64, 128, 256), (256, 512), (4, 8), (1, 4)):
                if bm * bn > 128 * 256 or (bm >= 64 and T < 256):
                    continue
                c = dict(cfg, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, num_warps=nw,
                         waves_per_eu=1 if bm * bn >= 128 * 128 else 2, num_stages=2)
                s, e_, n_ = _prepare_expert_assignment(ti, {"BLOCK_SIZE_M": bm}, T, TOPK, E, None)
                if gname == "gemm1":
                    f = lambda: invoke_mxfp4_mbs_moe_gemm(*a, w1, c1, None, s, e_, n_, TOPK, T * TOPK, MBS_ROW, c)
                else:
                    f = lambda: invoke_mxfp4_mbs_moe_gemm(*a2, w2, c3.view(T * TOPK, H), twf, s, e_, n_, 1, T * TOPK, MBS_ROW, c)
                try:
                    res.append((graph_us(f), f"{bm}x{bn}x{bk} w{nw} g{gm}"))
                except Exception:
                    pass
            res.sort()
            print(f"  {gname} best: " + " | ".join(f"{t:.1f} {n}" for t, n in res[:4]), flush=True)
