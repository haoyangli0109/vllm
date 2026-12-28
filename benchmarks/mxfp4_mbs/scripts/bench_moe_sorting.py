"""Per-row MBS MoE layer (us, CUDA graph): vLLM alignment + moe_sum vs AITER moe_sorting + atomic
second GEMM, by token count, for the Qwen3.5-35B-A3B TP1 and MiniMax TP4 shapes."""
import torch
import vllm.model_executor.layers.fused_moe.experts.mxfp4_mbs_moe as MOE
from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig, MoEActivation
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import MBS_ROW
from bench_moe import graph_us

if __name__ == "__main__":
    torch.manual_seed(0)
    for name, (E, H, I, topk) in {"qwen35_tp1": (256, 2048, 512, 8), "minimax_tp4": (128, 6144, 768, 4)}.items():
        w1 = MOE.quantize_moe_weight_mxfp4_mbs((torch.randn(E, 2 * I, H, device="cuda") * 0.02).to(torch.bfloat16), MBS_ROW, 16, True)
        w2 = MOE.quantize_moe_weight_mxfp4_mbs((torch.randn(E, H, I, device="cuda") * 0.02).to(torch.bfloat16), MBS_ROW, 16, True)
        print(name)
        for T in (1, 4, 16, 64, 128, 256, 512, 1024, 4096, 16384):
            x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
            tw, ti = torch.topk(torch.softmax(torch.randn(T, E, device="cuda"), -1), topk, dim=-1)
            tw, ti = tw / tw.sum(-1, keepdim=True), ti.to(torch.int32)
            out = torch.empty_like(x)
            f = lambda: MOE.fused_experts_mxfp4_mbs(x, w1, w2, tw, ti, MoEActivation.SILU, ApplyMoEActivationConfig(),
                                                    mb=MBS_ROW, act_mbs=True, output=out)
            MOE._AITER_SORTING_MIN_TOKENS = 1 << 30
            t_vllm = graph_us(f)
            MOE._AITER_SORTING_MIN_TOKENS = 1
            t_aiter = graph_us(f)
            print(f"  T={T:6d}: vllm align + moe_sum {t_vllm:8.1f}  aiter sorting + atomic {t_aiter:8.1f}  ratio {t_aiter / t_vllm:.2f}", flush=True)
