"""Experiment: _mbs_row_gemm_kernel with 1/f looked up in a 256-entry table (uint8 mantissas in, table in bias_ptr) (generated
from the module's source by exp_decode128's setup; only _mbs_row_epilogue is swapped)."""
import triton
import triton.language as tl
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    _grouped_tile, _mbs_row_apply, _xcd_remap)


@triton.jit
def _table_epilogue(offs_m, offs_n, M, N, am_ptr, wm_ptr, tab_ptr, ACT_F, W_F, HAS_BIAS):
    r_a = tl.zeros_like(offs_m).to(tl.float32) + 1.0
    r_w = tl.zeros_like(offs_n).to(tl.float32) + 1.0
    bias = tl.zeros_like(offs_n).to(tl.float32)
    if ACT_F:
        r_a = tl.load(tab_ptr + tl.load(am_ptr + tl.where(offs_m < M, offs_m, 0)).to(tl.int32))
    if W_F:
        r_w = tl.load(tab_ptr + tl.load(wm_ptr + tl.where(offs_n < N, offs_n, 0)).to(tl.int32))
    return r_a, r_w, bias


@triton.jit
def _gemm_table(
    a_ptr,
    b_ptr,
    c_ptr,
    as_ptr,
    bs_ptr,
    am_ptr,
    wm_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_asm,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    ACT_F: tl.constexpr,
    W_F: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    """C = A B^T for MXFP4 A [M, K] and B [N, K] (codes packed in K bytes, E8M0
    scales per 32 values), tiled as AITER's MXFP4 GEMM is. Without split-K the
    per-row MBS factors (and bias) are applied before the store; with split-K
    each slice stores its fp32 partial sum for _mbs_row_splitk_reduce_kernel."""
    # non-negative offsets let the AMD backend use buffer loads and stores
    tl.assume(stride_am > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_asm > 0)
    tl.assume(stride_bsn > 0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid = _xcd_remap(tl.program_id(0), num_pid_m * num_pid_n * NUM_KSPLIT, NUM_XCDS=8)
    pid_k = pid % NUM_KSPLIT
    pid = pid // NUM_KSPLIT
    if NUM_KSPLIT == 1:
        pid_m, pid_n = _grouped_tile(pid, num_pid_m, num_pid_n, GROUP_SIZE_M)
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(pid_k >= 0)
    if pid_k * (SPLITK_BLOCK_SIZE // 2) < K:
        num_k_iter = tl.cdiv(SPLITK_BLOCK_SIZE // 2, BLOCK_SIZE_K // 2)
        offs_k = tl.arange(0, BLOCK_SIZE_K // 2)
        offs_ks = tl.arange(0, BLOCK_SIZE_K // 32)
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        k0 = pid_k * (SPLITK_BLOCK_SIZE // 2)
        s0 = pid_k * (SPLITK_BLOCK_SIZE // 32)
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + (k0 + offs_k)[None, :]
        b_ptrs = b_ptr + offs_bn[None, :] * stride_bn + (k0 + offs_k)[:, None]
        as_ptrs = as_ptr + offs_am[:, None] * stride_asm + (s0 + offs_ks)[None, :]
        bs_ptrs = bs_ptr + offs_bn[:, None] * stride_bsn + (s0 + offs_ks)[None, :]
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if NUM_KSPLIT == 1:
            r_a, r_w, bias = _table_epilogue(
                offs_cm,
                offs_cn,
                M,
                N,
                am_ptr,
                wm_ptr,
                bias_ptr,
                ACT_F,
                W_F,
                HAS_BIAS,
            )
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(pid_k * num_k_iter, (pid_k + 1) * num_k_iter):
            if EVEN_K:
                a_s = tl.load(as_ptrs)
                b_s = tl.load(bs_ptrs, cache_modifier=cache_modifier)
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs, cache_modifier=cache_modifier)
            else:
                # out-of-range scales must read as 2^0, not 0xFF (NaN in E8M0)
                s_ok = offs_ks[None, :] < 2 * K // 32 - k * (BLOCK_SIZE_K // 32)
                k_left = K - k * (BLOCK_SIZE_K // 2)
                a_s = tl.load(as_ptrs, mask=s_ok, other=127)
                b_s = tl.load(
                    bs_ptrs, mask=s_ok, other=127, cache_modifier=cache_modifier
                )
                a = tl.load(a_ptrs, mask=offs_k[None, :] < k_left, other=0)
                b = tl.load(
                    b_ptrs,
                    mask=offs_k[:, None] < k_left,
                    other=0,
                    cache_modifier=cache_modifier,
                )
            acc = tl.dot_scaled(a, a_s, "e2m1", b, b_s, "e2m1", acc)
            a_ptrs += BLOCK_SIZE_K // 2
            b_ptrs += BLOCK_SIZE_K // 2
            as_ptrs += BLOCK_SIZE_K // 32
            bs_ptrs += BLOCK_SIZE_K // 32
        if NUM_KSPLIT == 1:
            acc = _mbs_row_apply(acc, r_a, r_w, bias, ACT_F, W_F, HAS_BIAS)
        c_ptrs = (
            c_ptr
            + pid_k * stride_ck
            + offs_cm[:, None].to(tl.int64) * stride_cm
            + offs_cn[None, :]
        )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)
