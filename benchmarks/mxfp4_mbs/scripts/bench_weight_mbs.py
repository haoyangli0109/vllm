"""Time of quantizing the weights at load (ms): per-row MBS-D (16 candidates on the linear grid, the
`mxfp4_mbs_row` default with VLLM_MXFP4_MBS_WEIGHT_GRID=linear) against plain MXFP4 (factors 1),
per weight shape and summed over Qwen3-8B (dense, 36 layers) and Qwen3.5-35B-A3B (40 layers: MoE
experts + dense layers)."""
import torch
from vllm.model_executor.layers.fused_moe.experts.mxfp4_mbs_moe import quantize_moe_weight_mxfp4_mbs
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import MBS_ROW, mbs_quantize


def ms(fn, n=5):
    fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / n


# (name, N, K, count per model)
DENSE = {
    "Qwen3-8B": [("qkv_proj", 6144, 4096, 36), ("o_proj", 4096, 4096, 36),
                 ("gate_up_proj", 24576, 4096, 36), ("down_proj", 4096, 12288, 36)],
    "Qwen3.5-35B-A3B": [("in_proj_qkvz", 12288, 2048, 30), ("in_proj_ba", 64, 2048, 30),
                        ("gdn out_proj", 2048, 4096, 30), ("attn qkv", 9216, 2048, 10),
                        ("attn o_proj", 2048, 4096, 10), ("shared gate_up", 1024, 2048, 40),
                        ("shared down", 2048, 512, 40)],
}
# (name, E, N, K, count per model)
MOE = {"Qwen3.5-35B-A3B": [("experts w13", 256, 1024, 2048, 40), ("experts w2", 256, 2048, 512, 40)]}

if __name__ == "__main__":
    torch.manual_seed(0)
    print(f"{'model':16s} {'weight':16s} {'shape':>20s} {'count':>5s} {'plain':>8s} {'mbs16':>8s} | per model: plain / mbs16 (ms)")
    for model in DENSE:
        tot_p = tot_m = 0.0
        for name, N, K, cnt in DENSE[model]:
            w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
            tp = ms(lambda: mbs_quantize(w, MBS_ROW, 1, False))
            tm = ms(lambda: mbs_quantize(w, MBS_ROW, 16, True, grid="linear"))
            tot_p, tot_m = tot_p + tp * cnt, tot_m + tm * cnt
            print(f"{model:16s} {name:16s} {f'{N}x{K}':>20s} {cnt:5d} {tp:8.3f} {tm:8.3f}")
        for name, E, N, K, cnt in MOE.get(model, []):
            w = (torch.randn(E, N, K, device="cuda") * 0.02).to(torch.bfloat16)
            tp = ms(lambda: quantize_moe_weight_mxfp4_mbs(w, MBS_ROW, 1, False), n=2)
            tm = ms(lambda: quantize_moe_weight_mxfp4_mbs(w, MBS_ROW, 16, True, grid="linear"), n=2)
            tot_p, tot_m = tot_p + tp * cnt, tot_m + tm * cnt
            print(f"{model:16s} {name:16s} {f'{E}x{N}x{K}':>20s} {cnt:5d} {tp:8.3f} {tm:8.3f}")
        print(f"{model:16s} {'TOTAL':16s} {'':>20s} {'':>5s} {'':>8s} {'':>8s} | {tot_p:8.1f} / {tot_m:8.1f}", flush=True)
