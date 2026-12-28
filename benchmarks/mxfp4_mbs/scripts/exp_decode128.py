"""Where the per-row MBS overhead of a dense linear layer at decode-128 size (M = 128) goes, and
prototypes to shrink it (CUDA-graph us, Qwen3-8B shapes):
  quant: the activation quantizer without factors (plain), as now (mbs), reusing the per-32
         maxima for the scaled values (reuse; bit-identical: rounding is monotonic), with 2/8 warps;
  gemm:  the GEMM without factors (plain), with only the activation / only the weight factors,
         with both (mbs, as now: uint8 mantissas, correctly rounded 1/f in the kernel), and with
         both factors given as fp32 reciprocals (recip; bit-identical to the division in-kernel)."""
import sys

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.quantization.utils import mxfp4_mbs_utils as U
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import _e8m0_even, _fp4_code, _fp4_pack, _static_m
from bench_linear import SHAPES
from bench_moe import graph_us


@triton.jit
def _quant_rows_exp(x_ptr, q_ptr, s_ptr, m_ptr, M, K, stride_xm, stride_qm, stride_sm,
                    KP: tl.constexpr, BLOCK_M: tl.constexpr, USE_MBS: tl.constexpr, REUSE: tl.constexpr,
                    CVT: tl.constexpr = False):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = offs_m < M
    offs_k = tl.arange(0, KP)
    x = tl.load(x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
                mask=row_ok[:, None] & (offs_k < K)[None, :], other=0.0).to(tl.float32)
    xs = x.reshape(BLOCK_M, KP // 32, 32)
    gmax = tl.max(tl.abs(xs), axis=2)
    if USE_MBS:
        mval = _static_m(tl.max(gmax, axis=1), BLOCK_M)
        tl.store(m_ptr + offs_m, mval.to(tl.uint8), mask=row_ok)
        f = 1.0 + mval.to(tl.float32) * (1.0 / 256.0)
        xs = xs * f[:, None, None]
        if REUSE:
            gmax = gmax * f[:, None]
        else:
            gmax = tl.max(tl.abs(xs), axis=2)
    e = _e8m0_even(gmax)
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    qx = xs * inv[:, :, None]
    if CVT:
        b = _fp4_pack(qx.reshape(BLOCK_M, KP), BLOCK_M, KP, True)
        q_words = tl.sum(b.reshape(BLOCK_M, KP // 8, 4).to(tl.uint32)
                         << (tl.arange(0, 4) * 8).to(tl.uint32)[None, None, :], axis=2)
    else:
        code = _fp4_code(tl.abs(qx)) | (((qx.to(tl.int32, bitcast=True) >> 31) & 1) << 3)
        q_words = tl.sum(code.reshape(BLOCK_M, KP // 8, 8).to(tl.uint32)
                         << (tl.arange(0, 8) * 4).to(tl.uint32)[None, None, :], axis=2)
    offs_qw = tl.arange(0, KP // 8)
    tl.store(q_ptr + offs_m[:, None].to(tl.int64) * stride_qm + offs_qw[None, :],
             q_words.to(tl.int32, bitcast=True), mask=row_ok[:, None] & (offs_qw < K // 8)[None, :])
    s_words = tl.sum((e + 127).reshape(BLOCK_M, KP // 128, 4).to(tl.uint32)
                     << (tl.arange(0, 4) * 8).to(tl.uint32)[None, None, :], axis=2)
    offs_sw = tl.arange(0, KP // 128)
    tl.store(s_ptr + offs_m[:, None].to(tl.int64) * stride_sm + offs_sw[None, :],
             s_words.to(tl.int32, bitcast=True), mask=row_ok[:, None] & (offs_sw < K // 128)[None, :])


def quant_exp(x, use_mbs, reuse, warps=None, block_m=1, cvt=False):
    M, K = x.shape
    kp = triton.next_power_of_2(K)
    q = torch.empty(M, K // 2, dtype=torch.uint8, device=x.device)
    s = torch.empty(M, K // 32, dtype=torch.uint8, device=x.device)
    m = torch.empty(M, 1, dtype=torch.uint8, device=x.device)
    warps = warps or (8 if block_m * kp >= 8192 else 4)
    qw, sw = q.view(torch.int32), s.view(torch.int32)
    _quant_rows_exp[(triton.cdiv(M, block_m),)](x, qw, sw, m, M, K, x.stride(0), qw.stride(0), sw.stride(0),
                                                 KP=kp, BLOCK_M=block_m, USE_MBS=use_mbs, REUSE=reuse,
                                                 CVT=cvt, num_warps=warps)
    return q, s, m if use_mbs else None


def gemm_call(xq, xs, am, wq, ws, wm, act_f, w_f, recip):
    """mbs_row_gemm with the kernel flags set by hand; recip: am / wm hold fp32 1/f."""
    M, K = xq.shape
    N = wq.shape[0]
    out = torch.empty(M, N, dtype=torch.bfloat16, device=xq.device)
    cfg = U._mbs_row_gemm_config(M, N, K)
    assert cfg["NUM_KSPLIT"] == 1
    kern = {"recip": _gemm_recip, "table": _gemm_table}.get(recip, U._mbs_row_gemm_kernel)
    grid = (triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),)
    kern[grid](xq, wq, out, xs, ws, am if act_f else xq, wm if w_f else xq, TAB if recip == "table" else xq, M, N, K,
               xq.stride(0), wq.stride(0), 0, out.stride(0), xs.stride(0), ws.stride(0),
               BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"], BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
               BLOCK_SIZE_K=cfg["BLOCK_SIZE_K"], GROUP_SIZE_M=cfg["GROUP_SIZE_M"], NUM_KSPLIT=1,
               SPLITK_BLOCK_SIZE=2 * K, EVEN_K=K % (cfg["BLOCK_SIZE_K"] // 2) == 0,
               ACT_F=act_f, W_F=w_f, HAS_BIAS=False, cache_modifier=cfg["cache_modifier"],
               num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
               waves_per_eu=cfg["waves_per_eu"], matrix_instr_nonkdim=cfg["matrix_instr_nonkdim"])
    return out


from exp_gemm_recip import _gemm_recip  # noqa: E402  (see exp_gemm_recip.py)
from exp_gemm_table import _gemm_table  # noqa: E402  (see exp_gemm_table.py)

def quant_1pass(x, use_mbs, warps):
    M, K = x.shape
    q = torch.empty(M, K // 2, dtype=torch.uint8, device=x.device)
    s = torch.empty(M, K // 32, dtype=torch.uint8, device=x.device)
    m = torch.empty(M, 1, dtype=torch.uint8, device=x.device) if use_mbs else None
    U._mbs_quantize_row_1pass(x, q, s, m, num_warps=warps)
    return q, s, m


def quant_2pass(x, use_mbs, block_m=None):
    """_mbs_quantize_row's split two-pass branch (each program re-reads its rows for the factor)."""
    M, K = x.shape
    chunk = 256 if K % 256 == 0 else 128
    q = torch.empty(M, K // 2, dtype=torch.uint8, device=x.device)
    s = torch.empty(M, K // 32, dtype=torch.uint8, device=x.device)
    m = torch.empty(M, 1, dtype=torch.uint8, device=x.device) if use_mbs else None
    n_chunks = K // chunk
    if block_m is None:
        block_m = min(32, triton.next_power_of_2(M))
        while block_m > 2 and triton.cdiv(M, block_m) < 256:
            block_m //= 2
    split = min(n_chunks, max(1, triton.cdiv(512, triton.cdiv(M, block_m))))
    cpp = triton.cdiv(n_chunks, split)
    amax_chunk = min(triton.next_power_of_2(K), max(chunk, 16384 // block_m))
    qw, sw = q.view(torch.int32), s.view(torch.int32)
    U._mbs_quant_row_kernel[(triton.cdiv(M, block_m), triton.cdiv(n_chunks, cpp))](
        x, qw, sw, m if m is not None else q, U._candidates(1, x.device), M, K, x.stride(0), qw.stride(0),
        sw.stride(0), cpp, CHUNK=chunk, AMAX_CHUNK=amax_chunk, BLOCK_M=block_m, NCAND=1, LINEAR=True,
        USE_MBS=use_mbs, FIXED_M=False, num_warps=4 if block_m * amax_chunk >= 4096 else 2)
    return q, s, m


TAB = None

if __name__ == "__main__":
    torch.manual_seed(0)
    TAB = torch.div(1.0, 1.0 + torch.arange(256, device="cuda", dtype=torch.float32) / 256.0)
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    variants = [(1, 4, False), (1, 8, False), (2, 8, False), (2, 16, False), (1, 4, True), (1, 8, True), (2, 8, True)]
    print(f"== M = {M}: quant plain/mbs for (block_m, warps, cvt)")
    print(f"{'layer':13s} | " + " ".join(f"{str(v):>15s}" for v in variants))
    for name, (N, K) in SHAPES.items():
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        ref = U.mbs_quantize(x, U.MBS_ROW, 1, True)
        cells = []
        for bm, wp, cvt in variants:
            alt = quant_exp(x, True, False, warps=wp, block_m=bm, cvt=cvt)
            ok = all(torch.equal(a, b) for a, b in zip(ref, alt))
            tp = graph_us(lambda: quant_exp(x, False, False, warps=wp, block_m=bm, cvt=cvt))
            tm = graph_us(lambda: quant_exp(x, True, False, warps=wp, block_m=bm, cvt=cvt))
            cells.append(f"{tp:5.2f}/{tm:5.2f}{'' if ok else '!'}")
        print(f"{name:13s} | " + " ".join(f"{c:>15s}" for c in cells), flush=True)
