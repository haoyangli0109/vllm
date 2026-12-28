"""Experiment: per-row MBS W4A4 linear for few rows as one kernel. The GEMM reads the bf16
activation, takes each row's static MBS factor from a maximum pass over the row, and quantizes
the A tiles to MXFP4 in registers (gfx950 v_cvt_scalef32_pk_fp4_f32) before tl.dot_scaled.
Checks it against mbs_row_linear and times configurations (CUDA graph, us)."""
import itertools
import sys

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW, _e8m0_even, _fp4_code, _mbs_row_apply, _mbs_row_epilogue, _static_m, mbs_quantize,
    mbs_row_linear)
from bench_linear import SHAPES
from bench_moe import graph_us


@triton.jit
def _pack_fp4(qx, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, USE_CVT: tl.constexpr):
    """qx [BLOCK_M, BLOCK_K] (already divided by the E8M0 scale) -> packed e2m1 [BLOCK_M, BLOCK_K/2]."""
    if USE_CVT:
        lo, hi = tl.split(qx.reshape(BLOCK_M, BLOCK_K // 2, 2))
        return tl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3", "=v,v,v,v",
            args=[lo, hi, 1.0], dtype=tl.int32, is_pure=True, pack=1).to(tl.uint8)
    code = _fp4_code(tl.abs(qx)) | (((qx.to(tl.int32, bitcast=True) >> 31) & 1) << 3)
    lo, hi = tl.split(code.reshape(BLOCK_M, BLOCK_K // 2, 2))
    return (lo | (hi << 4)).to(tl.uint8)


@triton.jit
def _a16_kernel(x_ptr, b_ptr, c_ptr, bs_ptr, am_ptr, wm_ptr, bias_ptr,
                M, N, K, stride_xm, stride_bn, stride_cm, stride_bsn,
                BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
                AMAX_CHUNK: tl.constexpr, EVEN_K: tl.constexpr, ACT_MBS: tl.constexpr,
                W_F: tl.constexpr, HAS_BIAS: tl.constexpr, USE_CVT: tl.constexpr,
                cache_modifier: tl.constexpr):
    tl.assume(stride_xm > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_bsn > 0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid = tl.program_id(0)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    row_ok = offs_m < M
    x_rows = x_ptr + tl.where(row_ok, offs_m, 0)[:, None] * stride_xm
    if ACT_MBS:
        amax = tl.zeros((BLOCK_SIZE_M,), tl.float32)
        offs_c = tl.arange(0, AMAX_CHUNK)
        for k0 in range(0, K, AMAX_CHUNK):
            xa = tl.load(x_rows + (k0 + offs_c)[None, :],
                         mask=row_ok[:, None] & ((k0 + offs_c) < K)[None, :], other=0.0)
            amax = tl.maximum(amax, tl.max(tl.abs(xa), axis=1).to(tl.float32))
        mval = _static_m(amax, BLOCK_SIZE_M)
        f = 1.0 + mval.to(tl.float32) * (1.0 / 256.0)
        if pid_n == 0:
            tl.store(am_ptr + offs_m, mval.to(tl.uint8), mask=row_ok)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_kb = tl.arange(0, BLOCK_SIZE_K // 2)
    offs_ks = tl.arange(0, BLOCK_SIZE_K // 32)
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    a_ptrs = x_rows + offs_k[None, :]
    b_ptrs = b_ptr + offs_bn[None, :] * stride_bn + offs_kb[:, None]
    bs_ptrs = bs_ptr + offs_bn[:, None] * stride_bsn + offs_ks[None, :]
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=row_ok[:, None], other=0.0)
            b = tl.load(b_ptrs, cache_modifier=cache_modifier)
            b_s = tl.load(bs_ptrs, cache_modifier=cache_modifier)
        else:
            k_left = K - k * BLOCK_SIZE_K
            a = tl.load(a_ptrs, mask=row_ok[:, None] & (offs_k[None, :] < k_left), other=0.0)
            b = tl.load(b_ptrs, mask=offs_kb[:, None] < k_left // 2, other=0,
                        cache_modifier=cache_modifier)
            b_s = tl.load(bs_ptrs, mask=offs_ks[None, :] < k_left // 32, other=127,
                          cache_modifier=cache_modifier)
        xs = a.to(tl.float32)
        if ACT_MBS:
            xs = xs * f[:, None]
        xs = xs.reshape(BLOCK_SIZE_M, BLOCK_SIZE_K // 32, 32)
        e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
        inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
        qx = (xs * inv[:, :, None]).reshape(BLOCK_SIZE_M, BLOCK_SIZE_K)
        a_q = _pack_fp4(qx, BLOCK_SIZE_M, BLOCK_SIZE_K, USE_CVT)
        a_s = (e + 127).to(tl.uint8)
        acc = tl.dot_scaled(a_q, a_s, "e2m1", b, b_s, "e2m1", acc)
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K // 2
        bs_ptrs += BLOCK_SIZE_K // 32
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if ACT_MBS:
        acc = acc * tl.math.div_rn(tl.full((), 1.0, tl.float32), f)[:, None]
    r_a, r_w, bias = _mbs_row_epilogue(offs_m, offs_cn, M, N, am_ptr, wm_ptr, bias_ptr, False, W_F, HAS_BIAS)
    acc = _mbs_row_apply(acc, r_a, r_w, bias, False, W_F, HAS_BIAS)
    c_ptrs = c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_cn[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=row_ok[:, None] & (offs_cn[None, :] < N))


@triton.jit
def _a16_onek_kernel(x_ptr, b_ptr, c_ptr, bs_ptr, am_ptr, wm_ptr, bias_ptr,
                     M, N, K, stride_xm, stride_bn, stride_cm, stride_bsn,
                     BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
                     ACT_MBS: tl.constexpr, W_F: tl.constexpr, HAS_BIAS: tl.constexpr,
                     USE_CVT: tl.constexpr, cache_modifier: tl.constexpr):
    """The whole K (<= BLOCK_SIZE_K) in one step: every load is issued up front and the row
    maximum comes from the loaded activation tile."""
    tl.assume(stride_xm > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_bsn > 0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid = tl.program_id(0)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    row_ok = offs_m < M
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_kb = tl.arange(0, BLOCK_SIZE_K // 2)
    offs_ks = tl.arange(0, BLOCK_SIZE_K // 32)
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    a = tl.load(x_ptr + tl.where(row_ok, offs_m, 0)[:, None] * stride_xm + offs_k[None, :],
                mask=row_ok[:, None] & (offs_k < K)[None, :], other=0.0)
    b = tl.load(b_ptr + offs_bn[None, :] * stride_bn + offs_kb[:, None],
                mask=(offs_kb < K // 2)[:, None], other=0, cache_modifier=cache_modifier)
    b_s = tl.load(bs_ptr + offs_bn[:, None] * stride_bsn + offs_ks[None, :],
                  mask=(offs_ks < K // 32)[None, :], other=127, cache_modifier=cache_modifier)
    xs = a.to(tl.float32)
    if ACT_MBS:
        mval = _static_m(tl.max(tl.abs(xs), axis=1), BLOCK_SIZE_M)
        f = 1.0 + mval.to(tl.float32) * (1.0 / 256.0)
        if pid_n == 0:
            tl.store(am_ptr + offs_m, mval.to(tl.uint8), mask=row_ok)
        xs = xs * f[:, None]
    xs = xs.reshape(BLOCK_SIZE_M, BLOCK_SIZE_K // 32, 32)
    e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    qx = (xs * inv[:, :, None]).reshape(BLOCK_SIZE_M, BLOCK_SIZE_K)
    a_q = _pack_fp4(qx, BLOCK_SIZE_M, BLOCK_SIZE_K, USE_CVT)
    acc = tl.dot_scaled(a_q, (e + 127).to(tl.uint8), "e2m1", b, b_s, "e2m1",
                        tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32))
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if ACT_MBS:
        acc = acc * tl.math.div_rn(tl.full((), 1.0, tl.float32), f)[:, None]
    r_a, r_w, bias = _mbs_row_epilogue(offs_m, offs_cn, M, N, am_ptr, wm_ptr, bias_ptr, False, W_F, HAS_BIAS)
    acc = _mbs_row_apply(acc, r_a, r_w, bias, False, W_F, HAS_BIAS)
    c_ptrs = c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_cn[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=row_ok[:, None] & (offs_cn[None, :] < N))


def a16_onek_linear(x, wq, ws, wm, bias=None, act_mbs=True, bm=None, bn=16, warps=4, wpe=2,
                    cm=".cg", cvt=True):
    M, K = x.shape
    N = wq.shape[0]
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    am = torch.empty(M, 1, dtype=torch.uint8, device=x.device)
    bm = bm or max(1, triton.next_power_of_2(M))
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _a16_onek_kernel[grid](x, wq, out, ws, am, wm if wm is not None else am,
                           bias if bias is not None else am,
                           M, N, K, x.stride(0), wq.stride(0), out.stride(0), ws.stride(0),
                           BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=triton.next_power_of_2(K),
                           ACT_MBS=act_mbs, W_F=wm is not None, HAS_BIAS=bias is not None,
                           USE_CVT=cvt, cache_modifier=cm, num_warps=warps, num_stages=1,
                           waves_per_eu=wpe, matrix_instr_nonkdim=16)
    return out


def a16_linear(x, wq, ws, wm, bias=None, act_mbs=True, bm=None, bn=64, bk=512, warps=4,
               stages=2, wpe=2, cm=".cg", cvt=True, amax_chunk=None):
    M, K = x.shape
    N = wq.shape[0]
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    am = torch.empty(M, 1, dtype=torch.uint8, device=x.device)
    bm = bm or max(1, triton.next_power_of_2(M))
    amax_chunk = amax_chunk or min(triton.next_power_of_2(K), max(256, 8192 // bm))
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _a16_kernel[grid](x, wq, out, ws, am, wm if wm is not None else am, bias if bias is not None else am,
                      M, N, K, x.stride(0), wq.stride(0), out.stride(0), ws.stride(0),
                      BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk, AMAX_CHUNK=amax_chunk,
                      EVEN_K=K % bk == 0, ACT_MBS=act_mbs, W_F=wm is not None, HAS_BIAS=bias is not None,
                      USE_CVT=cvt, cache_modifier=cm, num_warps=warps, num_stages=stages,
                      waves_per_eu=wpe, matrix_instr_nonkdim=16)
    return out


GRIDS = {  # (BLOCK_N, BLOCK_K, num_warps, num_stages, waves_per_eu, cache_modifier)
    "coarse": ((16, 32, 64, 128), (256, 512, 1024), (4,), (1, 2), (2,), (".cg",)),
    "fine": ((16, 32, 64), (256, 512, 1024), (2, 4, 8), (1, 2, 3), (1, 2, 4), (".cg", None)),
}

if __name__ == "__main__":
    torch.manual_seed(0)
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    GRID = GRIDS.get(mode)
    MS = [int(m) for m in sys.argv[2:]] or [1]
    for name, (N, K) in SHAPES.items():
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        wq, ws, wm = mbs_quantize(w, MBS_ROW, 16, True, grid="linear")
        for M in (1, 2, 4, 8, 16):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            ref = mbs_row_linear(x, wq, ws, wm)
            if mode == "check":
                for bm in sorted({max(1, triton.next_power_of_2(M)), 16}):
                    for cvt in (True, False):
                        try:
                            y = a16_linear(x, wq, ws, wm, bm=bm, cvt=cvt)
                        except Exception as ex:  # noqa: BLE001
                            print(f"{name} M={M} bm={bm} cvt={cvt}: FAIL {type(ex).__name__}: {str(ex)[:200]}")
                            continue
                        d = (y.float() - ref.float()).abs()
                        print(f"{name:13s} M={M:<2d} bm={bm:<2d} cvt={cvt:d} exact={(d == 0).float().mean():.4f} "
                              f"maxdiff={d.max():.3e} rel={d.max() / ref.float().abs().max():.2e}", flush=True)
            elif mode == "onek" and M in MS:
                y = a16_onek_linear(x, wq, ws, wm)
                exact = (y == ref).float().mean().item()
                res = []
                for bn, warps, wpe, cm in itertools.product((16, 32, 64), (4, 8), (1, 2), (".cg", None)):
                    try:
                        t = graph_us(lambda: a16_onek_linear(x, wq, ws, wm, bn=bn, warps=warps, wpe=wpe, cm=cm))
                    except Exception as ex:  # noqa: BLE001
                        print("fail", bn, warps, wpe, cm, str(ex)[:120])
                        continue
                    res.append((t, (bn, warps, wpe, cm)))
                res.sort()
                top = "  ".join(f"{t:5.1f}{c}" for t, c in res[:4])
                print(f"{name:13s} M={M:<2d} exact={exact:.4f} | {top}", flush=True)
            elif M in MS:
                res = []
                bm0 = max(1, triton.next_power_of_2(M))
                for bn, bk, warps, stages, wpe, cm in itertools.product(*GRID):
                    try:
                        t = graph_us(lambda: a16_linear(x, wq, ws, wm, bm=bm0, bn=bn, bk=bk, warps=warps,
                                                        stages=stages, wpe=wpe, cm=cm))
                    except Exception:  # noqa: BLE001
                        continue
                    res.append((t, (bm0, bn, bk, warps, stages, wpe, cm)))
                res.sort()
                t_ref = graph_us(lambda: mbs_row_linear(x, wq, ws, wm))
                top = "  ".join(f"{t:5.1f}{c}" for t, c in res[:4])
                print(f"{name:13s} M={M:<2d} cur={t_ref:5.1f} | {top}", flush=True)
