import sys, torch
sys.path.insert(0, "/home/haoyanli/a121_quark/nho2_mbs_row/tests/kernels/moe")
import test_mxfp4_mbs_moe as T  # reuses its reference helpers
from vllm.model_executor.layers.fused_moe.experts.mxfp4_mbs_moe import (
    fused_experts_mxfp4_mbs, get_mxfp4_mbs_moe_config, invoke_mxfp4_mbs_moe_gemm,
    quantize_moe_weight_mxfp4_mbs)
from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig, MoEActivation
from vllm.model_executor.layers.fused_moe.fused_moe import _prepare_expert_assignment
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import MBS_ROW, mbs_quantize
mb = MBS_ROW
worst_gemm, worst_moe = 0.0, 0.0
for (E, K, N, top_k) in [(16, 1024, 1024, 4), (8, 2560, 1280, 4), (8, 640, 2560, 2), (4, 6144, 3072, 2)]:
    for t in (1, 7, 64, 333, 2049):
        for act_mbs, w_mbs in T.SIDES:
            torch.manual_seed(0)
            x = torch.randn(t, K, device="cuda", dtype=torch.bfloat16)
            w = (torch.randn(E, N, K, device="cuda") * 0.05).to(torch.bfloat16)
            W = quantize_moe_weight_mxfp4_mbs(w, mb=mb, ncand=16, use_mbs=w_mbs)
            ids = torch.stack([torch.randperm(E, device="cuda")[:top_k] for _ in range(t)]).to(torch.int32)
            cfg = get_mxfp4_mbs_moe_config(t, mb)
            sid, eid, npp = _prepare_expert_assignment(ids, {"BLOCK_SIZE_M": cfg["BLOCK_M"]}, t, top_k, E, None)
            a_q, a_s, a_m = mbs_quantize(x, mb=mb, ncand=1, use_mbs=act_mbs)
            c = torch.full((t * top_k, N), float("nan"), device="cuda")
            invoke_mxfp4_mbs_moe_gemm(a_q, a_s, a_m, W, c, None, sid, eid, npp, top_k, t * top_k, mb, cfg)
            xq = T._act_qdq(x, mb, act_mbs).repeat_interleave(top_k, 0)
            wf = T._weight_fp32(W, mb)
            flat = ids.view(-1).long()
            ref = torch.empty_like(c)
            for e in flat.unique().tolist():
                r = (flat == e).nonzero(as_tuple=True)[0]
                ref[r] = xq[r] @ wf[e].T
            err = ((c - ref).abs() / (ref.abs() + 1e-5)).max().item()
            torch.testing.assert_close(c, ref, rtol=1e-5, atol=1e-5 * max(1, K // 1024))
            worst_gemm = max(worst_gemm, (c - ref).abs().max().item() / ref.abs().max().item())
    # whole MoE (w13 [E, 2I, H], w2 [E, H, I]) with H = K, I = N // 2
    H, I = K, N // 2
    if I % 128:
        continue
    for t in (1, 7, 64, 333):
        for act_mbs, w_mbs in T.SIDES:
            torch.manual_seed(0)
            x = torch.randn(t, H, device="cuda", dtype=torch.bfloat16)
            w13 = (torch.randn(E, 2 * I, H, device="cuda") * 0.05).to(torch.bfloat16)
            w2 = (torch.randn(E, H, I, device="cuda") * 0.05).to(torch.bfloat16)
            W1 = quantize_moe_weight_mxfp4_mbs(w13, mb=mb, ncand=16, use_mbs=w_mbs)
            W2 = quantize_moe_weight_mxfp4_mbs(w2, mb=mb, ncand=16, use_mbs=w_mbs)
            tw, ti = T._routing(t, E, top_k, "cuda")
            out = fused_experts_mxfp4_mbs(x, W1, W2, tw, ti, MoEActivation.SWIGLUOAI_UNINTERLEAVE,
                                          ApplyMoEActivationConfig(clamp_limit=T.LIMIT, alpha=T.ALPHA, beta=T.BETA),
                                          mb=mb, act_mbs=act_mbs)
            ref = T._reference(x, W1, W2, tw, ti, mb, act_mbs)
            rel = ((out.float() - ref).norm() / ref.norm()).item()
            assert rel < (3e-3 if H <= 2560 else 6e-3), (E, H, I, t, act_mbs, w_mbs, rel)
            worst_moe = max(worst_moe, rel)
    print(f"E={E} K={K} N={N}: gemm and moe ok", flush=True)
print(f"worst gemm max-abs-err / max|ref| = {worst_gemm:.2e}; worst moe rel = {worst_moe:.2e}")
