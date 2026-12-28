"""Kernel time (us, CUDA graph) of MXFP4 MBS by factor granularity on the Qwen3-8B dense shapes:
plain MXFP4, per-row factors (the production kernels) and macro blocks of 256/128/64/32 k.

Dense layers have no macro block path, so the macro block GEMM here is the production dense
kernel (_mbs_row_gemm_kernel: same tiling, configs, split-K and reduce) with the main loop of the
MBS MoE kernel: entering macro block kb the accumulator is multiplied by f[kb]/f[kb-1] of both
sides, the epilogue by 1/f of the last block. Macro blocks under 128 k are shorter than one
scaled MFMA (16x16x128 e2m1); they run either as dots of MB k ("direct", what Triton makes of
them) or as one zero-padded 128-k dot per macro block ("masked"). Activations: mbs_quantize for
MB >= 128, below that a variant of _mbs_quant_kernel holding 128 k per program. Weights carry
MBS-S factors; the time does not depend on their values.

usage: python bench_block_sizes.py [check|probe|bench] [layer ...]"""
import sys

import torch
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW, _e8m0_even, _fp4_code, _grouped_tile, _mbs_factor, _mbs_row_gemm_config,
    _mbs_row_splitk_reduce_kernel, _xcd_remap, mbs_dequant, mbs_quant_ref, mbs_quantize, mbs_recip,
    mbs_row_gemm, mbs_row_linear)
from vllm.triton_utils import tl, triton
from bench_moe import graph_us

SHAPES = {"qkv_proj": (6144, 4096), "o_proj": (4096, 4096), "gate_up_proj": (24576, 4096), "down_proj": (4096, 12288)}
MS = (1, 16, 128, 1024, 8192)
MBS = (256, 128, 64, 32)


@triton.jit
def _pg_quant_kernel(x_ptr, q_ptr, s_ptr, m_ptr, M, stride_xm, stride_qm, stride_sm, stride_mm,
                     MB: tl.constexpr, CHUNK: tl.constexpr, BLOCK_M: tl.constexpr, RECIP: tl.constexpr):
    """_mbs_quant_kernel with MBS-S factors per MB k inside a program of BLOCK_M rows x CHUNK k;
    RECIP stores 1/f (fp32) in place of the mantissas."""
    NSUB: tl.constexpr = CHUNK // MB
    pid_m = tl.program_id(0)
    kc = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = offs_m < M
    offs_k = kc * CHUNK + tl.arange(0, CHUNK)
    x = tl.load(x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
                mask=row_ok[:, None], other=0.0).to(tl.float32).reshape(BLOCK_M, NSUB, MB)
    six = tl.full((BLOCK_M, NSUB), 6.0, tl.float32)
    mval = (tl.math.div_rn(six, tl.max(tl.abs(x), axis=2)).to(tl.int32, bitcast=True) & 0x7F8000) >> 15
    f = 1.0 + mval.to(tl.float32) * (1.0 / 256.0)
    xs = (x * f[:, :, None]).reshape(BLOCK_M, CHUNK // 32, 32)
    offs_mb = kc * NSUB + tl.arange(0, NSUB)
    m_ptrs = m_ptr + offs_m[:, None].to(tl.int64) * stride_mm + offs_mb[None, :]
    if RECIP:
        tl.store(m_ptrs, tl.math.div_rn(tl.full((BLOCK_M, NSUB), 1.0, tl.float32), f), mask=row_ok[:, None])
    else:
        tl.store(m_ptrs, mval.to(tl.uint8), mask=row_ok[:, None])
    e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    qx = xs * inv[:, :, None]
    code = _fp4_code(tl.abs(qx)) | (((qx.to(tl.int32, bitcast=True) >> 31) & 1) << 3)
    q_words = tl.sum(code.reshape(BLOCK_M, CHUNK // 8, 8).to(tl.uint32)
                     << (tl.arange(0, 8) * 4).to(tl.uint32)[None, None, :], axis=2)
    offs_qw = kc * (CHUNK // 8) + tl.arange(0, CHUNK // 8)
    tl.store(q_ptr + offs_m[:, None].to(tl.int64) * stride_qm + offs_qw[None, :],
             q_words.to(tl.int32, bitcast=True), mask=row_ok[:, None])
    s_words = tl.sum((e + 127).reshape(BLOCK_M, CHUNK // 128, 4).to(tl.uint32)
                     << (tl.arange(0, 4) * 8).to(tl.uint32)[None, None, :], axis=2)
    offs_sw = kc * (CHUNK // 128) + tl.arange(0, CHUNK // 128)
    tl.store(s_ptr + offs_m[:, None].to(tl.int64) * stride_sm + offs_sw[None, :],
             s_words.to(tl.int32, bitcast=True), mask=row_ok[:, None])


def pg_quantize(x, mb, recip=False, own=False):
    """(q [M, K/2], s [M, K/32], m [M, K/mb]) with MBS-S factors per mb k (activations); recip:
    m holds 1/f in fp32. From 128 k on, mbs_quantize unless `own`."""
    if mb >= 128 and not recip and not own:
        return mbs_quantize(x, mb, 1, True)
    M, K = x.shape
    chunk = max(mb, 128)
    q = torch.empty(M, K // 2, dtype=torch.uint8, device=x.device)
    s = torch.empty(M, K // 32, dtype=torch.uint8, device=x.device)
    m = torch.empty(M, K // mb, dtype=torch.float32 if recip else torch.uint8, device=x.device)
    block_m = min(32, triton.next_power_of_2(M))
    while block_m > 8 and triton.cdiv(M, block_m) * (K // chunk) < 512:
        block_m //= 2
    num_warps = 4 if block_m * chunk >= 4096 else (2 if block_m * chunk >= 1024 else 1)
    qw, sw = q.view(torch.int32), s.view(torch.int32)
    _pg_quant_kernel[(triton.cdiv(M, block_m), K // chunk)](
        x, qw, sw, m, M, x.stride(0), qw.stride(0), sw.stride(0), m.stride(0),
        MB=mb, CHUNK=chunk, BLOCK_M=block_m, RECIP=recip, num_warps=num_warps)
    return q, s, m


@triton.jit
def _load_f4(am_ptrs, bm_ptrs, kb, stride_bmk, MBPI: tl.constexpr):
    """1/f of both sides for macro blocks kb .. kb + MBPI - 1 (MBPI <= 4; the rest repeat kb)."""
    a0 = tl.load(am_ptrs + kb)
    b0 = tl.load(bm_ptrs + kb * stride_bmk)
    a1, b1, a2, b2, a3, b3 = a0, b0, a0, b0, a0, b0
    if MBPI > 1:
        a1 = tl.load(am_ptrs + kb + 1)
        b1 = tl.load(bm_ptrs + (kb + 1) * stride_bmk)
    if MBPI > 2:
        a2 = tl.load(am_ptrs + kb + 2)
        b2 = tl.load(bm_ptrs + (kb + 2) * stride_bmk)
        a3 = tl.load(am_ptrs + kb + 3)
        b3 = tl.load(bm_ptrs + (kb + 3) * stride_bmk)
    return a0, b0, a1, b1, a2, b2, a3, b3


@triton.jit
def _pick(i: tl.constexpr, v0, v1, v2, v3):
    r = v0
    if i == 1:
        r = v1
    if i == 2:
        r = v2
    if i == 3:
        r = v3
    return r


@triton.jit
def _pg_step(acc, a_ptrs, b_ptrs, as_ptrs, bs_ptrs, offs_k, c0, d0, c1, d1, c2, d2, c3, d3,
             MB: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr, NSUB: tl.constexpr,
             cache_modifier: tl.constexpr):
    """One K iteration of FORM 3: NCH dots of CH k with NSUB macro blocks each, 1/f of A in c*,
    of B in d*."""
    for j in tl.static_range(NCH):
        a_s = tl.load(as_ptrs + j * (CH // 32))
        b_s = tl.load(bs_ptrs + j * (CH // 32), cache_modifier=cache_modifier)
        a = tl.load(a_ptrs + j * (CH // 2))
        b = tl.load(b_ptrs + j * (CH // 2), cache_modifier=cache_modifier)
        for t in tl.static_range(NSUB):
            if NSUB > 1:
                a_t = tl.where((offs_k // (MB // 2) == t)[None, :], a, tl.zeros_like(a))
            else:
                a_t = a
            sa = _pick(j * NSUB + t, c0, c1, c2, c3)
            sb = _pick(j * NSUB + t, d0, d1, d2, d3)
            p = tl.dot_scaled(a_t, a_s, "e2m1", b, b_s, "e2m1")
            acc = tl.math.fma(p, sa[:, None] * sb[None, :], acc)
    return acc


@triton.jit
def _pg_gemm_kernel(a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, am_ptr, bm_ptr, M, N, K,
                    stride_am, stride_bn, stride_ck, stride_cm, stride_asm, stride_bsn, stride_amm, stride_bmk,
                    MB: tl.constexpr, CH: tl.constexpr, HAS_F: tl.constexpr, FORM: tl.constexpr,
                    ROW_F: tl.constexpr,
                    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
                    GROUP_SIZE_M: tl.constexpr, NUM_KSPLIT: tl.constexpr, SPLITK_BLOCK_SIZE: tl.constexpr,
                    cache_modifier: tl.constexpr):
    """C = A B^T, K in packed bytes, factors per macro block of MB k on both sides (A [M, K/MB],
    B transposed [K/MB, N]). An iteration loads BLOCK_SIZE_K k as dots of CH k; CH > MB runs
    every macro block of a dot as a dot of its own with the other k zeroed.
    FORM 0 (the MBS MoE kernel's): one accumulator, rescaled by f[kb]/f[kb-1] (uint8 mantissas)
    before the dot of macro block kb. FORM 1: every macro block's dot starts from zero and is
    added with an FMA by its 1/(f_a f_b) (fp32 reciprocals), off the MFMA dependency chain.
    FORM 2: FORM 1 with the factors of the next iteration loaded one iteration ahead (MB <=
    BLOCK_SIZE_K <= 4 MB); otherwise their load latency is exposed in every iteration. FORM 3:
    FORM 2 unrolled twice over two register sets, so that the prefetched factors need no copy
    (the copy waits for the load) at the end of an iteration; even iteration counts only.
    ROW_F: per-row 1/f (A [M], B [N], fp32) in the epilogue, the main loop the plain one (as
    _mbs_row_gemm_kernel; with split-K the reduce kernel applies them)."""
    NCH: tl.constexpr = BLOCK_SIZE_K // CH
    NSUB: tl.constexpr = CH // MB if CH > MB else 1
    ITERS_PER_MB: tl.constexpr = MB // BLOCK_SIZE_K if MB > BLOCK_SIZE_K else 1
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
        offs_k = tl.arange(0, CH // 2)
        offs_ks = tl.arange(0, CH // 32)
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        k0 = pid_k * (SPLITK_BLOCK_SIZE // 2)
        s0 = pid_k * (SPLITK_BLOCK_SIZE // 32)
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + (k0 + offs_k)[None, :]
        b_ptrs = b_ptr + offs_bn[None, :] * stride_bn + (k0 + offs_k)[:, None]
        as_ptrs = as_ptr + offs_am[:, None] * stride_asm + (s0 + offs_ks)[None, :]
        bs_ptrs = bs_ptr + offs_bn[:, None] * stride_bsn + (s0 + offs_ks)[None, :]
        am_ptrs = am_ptr + offs_am * stride_amm
        bm_ptrs = bm_ptr + offs_bn
        f_a_prev = tl.full((BLOCK_SIZE_M,), 1.0, tl.float32)
        f_b_prev = tl.full((BLOCK_SIZE_N,), 1.0, tl.float32)
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        part = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if ROW_F and NUM_KSPLIT == 1:
            r_a = tl.load(am_ptr + offs_am)
            r_b = tl.load(bm_ptr + offs_bn)
        MBPI: tl.constexpr = BLOCK_SIZE_K // MB if MB < BLOCK_SIZE_K else 1
        k_last = (pid_k + 1) * num_k_iter - 1
        if HAS_F and FORM == 4:
            # diagnostic: FORM 3's arithmetic with factors fixed before the loop (no loads in it)
            sa0, sb0, sa1, sb1, sa2, sb2, sa3, sb3 = _load_f4(am_ptrs, bm_ptrs, 0, stride_bmk, MBPI)
            for k2 in range(pid_k * num_k_iter, (pid_k + 1) * num_k_iter):
                acc = _pg_step(acc, a_ptrs, b_ptrs, as_ptrs, bs_ptrs, offs_k, sa0, sb0, sa1, sb1, sa2, sb2,
                               sa3, sb3, MB, CH, NCH, NSUB, cache_modifier)
                a_ptrs += BLOCK_SIZE_K // 2
                b_ptrs += BLOCK_SIZE_K // 2
                as_ptrs += BLOCK_SIZE_K // 32
                bs_ptrs += BLOCK_SIZE_K // 32
        elif HAS_F and FORM == 3:
            sa0, sb0, sa1, sb1, sa2, sb2, sa3, sb3 = _load_f4(
                am_ptrs, bm_ptrs, pid_k * num_k_iter * MBPI, stride_bmk, MBPI)
            for k2 in range(pid_k * num_k_iter, (pid_k + 1) * num_k_iter, 2):
                ta0, tb0, ta1, tb1, ta2, tb2, ta3, tb3 = _load_f4(
                    am_ptrs, bm_ptrs, (k2 + 1) * MBPI, stride_bmk, MBPI)
                acc = _pg_step(acc, a_ptrs, b_ptrs, as_ptrs, bs_ptrs, offs_k, sa0, sb0, sa1, sb1, sa2, sb2,
                               sa3, sb3, MB, CH, NCH, NSUB, cache_modifier)
                a_ptrs += BLOCK_SIZE_K // 2
                b_ptrs += BLOCK_SIZE_K // 2
                as_ptrs += BLOCK_SIZE_K // 32
                bs_ptrs += BLOCK_SIZE_K // 32
                sa0, sb0, sa1, sb1, sa2, sb2, sa3, sb3 = _load_f4(
                    am_ptrs, bm_ptrs, tl.minimum(k2 + 2, k_last) * MBPI, stride_bmk, MBPI)
                acc = _pg_step(acc, a_ptrs, b_ptrs, as_ptrs, bs_ptrs, offs_k, ta0, tb0, ta1, tb1, ta2, tb2,
                               ta3, tb3, MB, CH, NCH, NSUB, cache_modifier)
                a_ptrs += BLOCK_SIZE_K // 2
                b_ptrs += BLOCK_SIZE_K // 2
                as_ptrs += BLOCK_SIZE_K // 32
                bs_ptrs += BLOCK_SIZE_K // 32
        else:
            if HAS_F and FORM == 2:
                sa0, sb0, sa1, sb1, sa2, sb2, sa3, sb3 = _load_f4(
                    am_ptrs, bm_ptrs, pid_k * num_k_iter * MBPI, stride_bmk, MBPI)
            for k in range(pid_k * num_k_iter, (pid_k + 1) * num_k_iter):
                if HAS_F and FORM == 2:
                    na0, nb0, na1, nb1, na2, nb2, na3, nb3 = _load_f4(
                        am_ptrs, bm_ptrs, tl.minimum(k + 1, k_last) * MBPI, stride_bmk, MBPI)
                if HAS_F and FORM == 0 and ITERS_PER_MB > 1:  # noqa: SIM102
                    if k % ITERS_PER_MB == 0:
                        kb = k // ITERS_PER_MB
                        f_a = _mbs_factor(am_ptrs + kb)
                        f_b = _mbs_factor(bm_ptrs + kb * stride_bmk)
                        acc = acc * tl.math.div_rn(f_a, f_a_prev)[:, None]
                        acc = acc * tl.math.div_rn(f_b, f_b_prev)[None, :]
                        f_a_prev = f_a
                        f_b_prev = f_b
                for j in tl.static_range(NCH):
                    a_s = tl.load(as_ptrs + j * (CH // 32))
                    b_s = tl.load(bs_ptrs + j * (CH // 32), cache_modifier=cache_modifier)
                    a = tl.load(a_ptrs + j * (CH // 2))
                    b = tl.load(b_ptrs + j * (CH // 2), cache_modifier=cache_modifier)
                    if HAS_F and ITERS_PER_MB == 1:
                        for t in tl.static_range(NSUB):
                            kb = (k * NCH + j) * NSUB + t
                            if NSUB > 1:
                                a_t = tl.where((offs_k // (MB // 2) == t)[None, :], a, tl.zeros_like(a))
                            else:
                                a_t = a
                            if FORM == 0:
                                f_a = _mbs_factor(am_ptrs + kb)
                                f_b = _mbs_factor(bm_ptrs + kb * stride_bmk)
                                r = tl.math.div_rn(f_a, f_a_prev)[:, None] * tl.math.div_rn(f_b, f_b_prev)[None, :]
                                f_a_prev = f_a
                                f_b_prev = f_b
                                acc = tl.dot_scaled(a_t, a_s, "e2m1", b, b_s, "e2m1", acc * r)
                            elif FORM == 1:
                                sa = tl.load(am_ptrs + kb)
                                sb = tl.load(bm_ptrs + kb * stride_bmk)
                                p = tl.dot_scaled(a_t, a_s, "e2m1", b, b_s, "e2m1")
                                acc = tl.math.fma(p, sa[:, None] * sb[None, :], acc)
                            else:
                                sa = _pick(j * NSUB + t, sa0, sa1, sa2, sa3)
                                sb = _pick(j * NSUB + t, sb0, sb1, sb2, sb3)
                                p = tl.dot_scaled(a_t, a_s, "e2m1", b, b_s, "e2m1")
                                acc = tl.math.fma(p, sa[:, None] * sb[None, :], acc)
                    elif HAS_F and FORM == 1:
                        part = tl.dot_scaled(a, a_s, "e2m1", b, b_s, "e2m1", part)
                    else:
                        acc = tl.dot_scaled(a, a_s, "e2m1", b, b_s, "e2m1", acc)
                if HAS_F and FORM == 1 and ITERS_PER_MB > 1:  # noqa: SIM102
                    if (k + 1) % ITERS_PER_MB == 0:
                        kb = k // ITERS_PER_MB
                        sa = tl.load(am_ptrs + kb)
                        sb = tl.load(bm_ptrs + kb * stride_bmk)
                        acc = tl.math.fma(part, sa[:, None] * sb[None, :], acc)
                        part = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                if HAS_F and FORM == 2:
                    sa0, sb0, sa1, sb1, sa2, sb2, sa3, sb3 = na0, nb0, na1, nb1, na2, nb2, na3, nb3
                a_ptrs += BLOCK_SIZE_K // 2
                b_ptrs += BLOCK_SIZE_K // 2
                as_ptrs += BLOCK_SIZE_K // 32
                bs_ptrs += BLOCK_SIZE_K // 32
        if HAS_F and FORM == 0:
            one = tl.full((), 1.0, tl.float32)
            acc = acc * tl.math.div_rn(one, f_a_prev)[:, None]
            acc = acc * tl.math.div_rn(one, f_b_prev)[None, :]
        if ROW_F and NUM_KSPLIT == 1:
            acc = acc * r_a[:, None]
            acc = acc * r_b[None, :]
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = c_ptr + pid_k * stride_ck + offs_cm[:, None].to(tl.int64) * stride_cm + offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def pg_config(M, N, K, mb, **over):
    """The production dense config with `over` applied; split-K slices cut at macro block
    boundaries."""
    cfg = _mbs_row_gemm_config(M, N, K // 2)
    cfg.update(over)
    if cfg["NUM_KSPLIT"] == 1:
        cfg["SPLITK_BLOCK_SIZE"] = K
    elif mb > 0 and cfg["SPLITK_BLOCK_SIZE"] % mb:
        cfg.update(NUM_KSPLIT=1, SPLITK_BLOCK_SIZE=K)
    return cfg


TILES = ((128, 128, 8), (256, 128, 8), (128, 64, 4), (64, 128, 4), (64, 64, 4))


def variants(M, N, K, mb, form=0):
    """Configs tried for a GEMM: the production one and, with other tiles and K steps, the ones
    the form can run (form 2: mb <= BLOCK_SIZE_K <= 4 mb)."""
    prod = pg_config(M, N, K, mb)
    out = {"prod": prod}
    if M > 256:
        for bm, bn, nw in TILES:
            for bk in (512, 256, 128):
                out[f"{bm}x{bn}x{bk}/{nw}"] = pg_config(M, N, K, mb, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn,
                                                        BLOCK_SIZE_K=bk, num_warps=nw,
                                                        waves_per_eu=1 if nw == 8 else 2)
    else:
        for bk in (512, 256, 128):
            if bk != prod["BLOCK_SIZE_K"] and prod["SPLITK_BLOCK_SIZE"] % bk == 0:
                out[f"bk{bk}"] = pg_config(M, N, K, mb, BLOCK_SIZE_K=bk)
    stage = lambda c: (c["BLOCK_SIZE_M"] + c["BLOCK_SIZE_N"]) * (c["BLOCK_SIZE_K"] // 2 + c["BLOCK_SIZE_K"] // 32)
    out = {n: c for n, c in out.items() if n == "prod" or stage(c) * c["num_stages"] <= 160 * 1024}
    if form >= 2:
        out = {n: c for n, c in out.items() if mb <= c["BLOCK_SIZE_K"] <= 4 * mb}
    if form == 3:
        out = {n: c for n, c in out.items() if (c["SPLITK_BLOCK_SIZE"] // c["BLOCK_SIZE_K"]) % 2 == 0}
    return out


def pg_gemm(xq, xs, xm, wq, ws, wmt, mb, masked=False, form=0, out_dtype=torch.bfloat16, config=None,
            nonkdim=None):
    """[M, N] = x W^T for factors per macro block of mb k (xm [M, K/mb], wmt [K/mb, N]: uint8
    mantissas for form 0, fp32 1/f for form 1); xm None: plain MXFP4 through the same kernel.
    Returns (out, compiled kernel)."""
    M, Kp = xq.shape
    N, K = wq.shape[0], 2 * xq.shape[1]
    row = xm is not None and mb == MBS_ROW
    has_f = xm is not None and not row
    cfg = dict(config) if config is not None else pg_config(M, N, K, mb if has_f else 0)
    block_k, ksplit, splitk = cfg["BLOCK_SIZE_K"], cfg["NUM_KSPLIT"], cfg["SPLITK_BLOCK_SIZE"]
    assert Kp % (block_k // 2) == 0 and splitk % block_k == 0 and Kp % (splitk // 2) == 0, cfg
    if row:
        assert xm.dtype == wmt.dtype == torch.float32 and xm.numel() == M and wmt.numel() == N
    if not has_f or mb >= block_k:
        ch = block_k
    elif masked:
        assert mb < 128
        ch = 128
    else:
        ch = mb
    if has_f:
        assert splitk % mb == 0 and (mb % block_k == 0 or block_k % mb == 0), (mb, cfg)
        assert (xm.dtype == torch.float32) == (form >= 1) and wmt.dtype == xm.dtype
        assert form < 2 or mb <= block_k <= 4 * mb, (mb, block_k)
        assert form != 3 or (splitk // block_k) % 2 == 0, cfg
    out = torch.empty(M, N, dtype=out_dtype, device=xq.device)
    c = out if ksplit == 1 else torch.empty(ksplit, M, N, dtype=torch.float32, device=xq.device)
    grid = (ksplit * triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),)
    k = _pg_gemm_kernel[grid](
        xq, wq, c, xs, ws, xm if xm is not None else xq, wmt if wmt is not None else wq, M, N, Kp,
        xq.stride(0), wq.stride(0), 0 if ksplit == 1 else c.stride(0), c.stride(-2), xs.stride(0), ws.stride(0),
        xm.stride(0) if has_f else 0, wmt.stride(0) if has_f else 0,
        MB=mb if has_f else block_k, CH=ch, HAS_F=has_f, FORM=form, ROW_F=row,
        BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"], BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"], BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=cfg["GROUP_SIZE_M"], NUM_KSPLIT=ksplit, SPLITK_BLOCK_SIZE=splitk,
        cache_modifier=cfg["cache_modifier"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
        waves_per_eu=cfg["waves_per_eu"], matrix_instr_nonkdim=nonkdim or cfg["matrix_instr_nonkdim"])
    if ksplit > 1:
        _mbs_row_splitk_reduce_kernel[(triton.cdiv(M, 16), triton.cdiv(N, 64))](
            c, out, xm if row else xq, wmt if row else xq, xq, M, N, c.stride(0), c.stride(1), out.stride(0),
            BLOCK_M=16, BLOCK_N=64, KSPLIT=triton.cdiv(Kp, splitk // 2), MAX_KSPLIT=triton.next_power_of_2(ksplit),
            ACT_F=row, W_F=row, HAS_BIAS=False, A_RECIP=row, W_RECIP=row)
    return out, k


def weights(w, mb, recip=False):
    """Weight operands: (q, s, factors as the GEMM reads them, mantissas row-major)."""
    if mb == MBS_ROW:
        q, s, m = mbs_quantize(w, MBS_ROW, 16, True, grid="linear")
        return q, s, mbs_recip(m), m
    q, s, m = mbs_quant_ref(w, mb, 1)
    f = 1.0 / (1.0 + m.float() / 256.0) if recip else m
    return q, s, f.t().contiguous(), m


def ways(mb):
    """(form, masked) pairs run for a macro block size."""
    if mb >= 128:
        return ((0, False), (1, False), (2, False), (3, False))
    return ((0, False), (0, True), (1, True), (2, True), (3, True))


def check(names):
    torch.manual_seed(0)
    for name in names:
        N, K = SHAPES[name]
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        wq1, ws1, wr1, _ = weights(w, MBS_ROW)
        for M in (1, 16, 300, 1024):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            x[:, ::97] *= 30  # outliers, so neighbouring macro blocks get different factors
            xq1, xs1, xr1 = mbs_quantize(x, MBS_ROW, 1, True, recip=True)
            ref1 = mbs_row_gemm(xq1, xs1, xr1, wq1, ws1, wr1, out_dtype=torch.float32)
            errs = []
            for cname, cfg in variants(M, N, K, 0).items():
                try:
                    out, _ = pg_gemm(xq1, xs1, xr1, wq1, ws1, wr1, MBS_ROW, out_dtype=torch.float32, config=cfg)
                except triton.runtime.errors.OutOfResources:
                    continue
                errs.append(((out - ref1).norm() / ref1.norm()).item())
            print(f"{name:12s} M={M:5d} per-row vs mbs_row_gemm: max rel diff {max(errs):.1e} over {len(errs)} configs",
                  flush=True)
            for mb in MBS:
                rq, rs, rm = mbs_quant_ref(x, mb, 1)
                qok = []
                for own in (False, True):
                    xq, xs, xm = pg_quantize(x, mb, own=own)
                    qok.append(torch.equal(xq, rq) and torch.equal(xs, rs) and torch.equal(xm, rm))
                xq, xs, xr = pg_quantize(x, mb, recip=True)
                qok.append(torch.equal(xq, rq) and torch.equal(xs, rs)
                           and torch.equal(xr, 1.0 / (1.0 + rm.float() / 256.0)))
                xq, xs, xm = pg_quantize(x, mb)
                wq, ws, wmt, wm = weights(w, mb)
                _, _, wrt, _ = weights(w, mb, recip=True)
                ref = mbs_dequant(xq, xs, xm, mb) @ mbs_dequant(wq, ws, wm, mb).t()
                errs = []
                for form, masked in ways(mb):
                    cfgs = variants(M, N, K, mb, form)
                    for cname in ("prod", "bk128", "bk256", "bk512", "128x128x128/8", "128x128x256/8"):
                        if cname not in cfgs:
                            continue
                        cfg = cfgs[cname]
                        fa, fb = (xm, wmt) if form == 0 else (xr, wrt)
                        try:
                            out, _ = pg_gemm(xq, xs, fa, wq, ws, fb, mb, masked, form, torch.float32, cfg)
                        except triton.runtime.errors.OutOfResources:
                            errs.append(f"f{form}{'m' if masked else ''}/{cname} (no LDS)")
                            continue
                        e = ((out - ref).norm() / ref.norm()).item()
                        errs.append(f"f{form}{'m' if masked else ''}/{cname} {e:.0e}")
                print(f"{name:12s} M={M:5d} mb={mb:3d} quant==ref {qok}  rel err " + "  ".join(errs), flush=True)


def probe(name, M):
    """GEMM time (us) of every form and config, with registers, spills and MFMA instructions."""
    import re
    N, K = SHAPES[name]
    torch.manual_seed(0)
    w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

    def run(label, fn):
        try:
            _, k = fn()
            asm = k.asm["amdgcn"]
            ins = re.findall(r"\b(v_mfma\w*)", asm)
            cnt = ",".join(f"{i.replace('v_mfma_', '')}:{ins.count(i)}" for i in sorted(set(ins)))
            meta = {key: re.search(rf"\.{key}:\s*(\d+)", asm) for key in ("vgpr_count", "agpr_count", "vgpr_spill_count")}
            meta = " ".join(f"{key.split('_')[0] if key != 'vgpr_spill_count' else 'spill'}={v.group(1) if v else '?'}"
                            for key, v in meta.items())
            print(f"{label:34s} {graph_us(fn):8.1f} us  {meta}  {cnt}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{label:34s} FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)

    xq0, xs0, _ = mbs_quantize(x, MBS_ROW, 1, False)
    pq, ps, _ = mbs_quantize(w, MBS_ROW, 1, False)
    rq, rs, rr, _ = weights(w, MBS_ROW)
    xq1, xs1, xr1 = mbs_quantize(x, MBS_ROW, 1, True, recip=True)
    print(f"{name} M={M}: production plain {graph_us(lambda: mbs_row_gemm(xq0, xs0, None, pq, ps, None)):.1f} us, "
          f"per-row {graph_us(lambda: mbs_row_gemm(xq1, xs1, xr1, rq, rs, rr)):.1f} us; "
          f"prod config {pg_config(M, N, K, 0)}", flush=True)
    for cname, cfg in variants(M, N, K, 0).items():
        run(f"plain {cname}", lambda: pg_gemm(xq0, xs0, None, pq, ps, None, 0, config=cfg))
    for mb in MBS:
        xq, xs, xm = pg_quantize(x, mb)
        _, _, xr = pg_quantize(x, mb, recip=True)
        wq, ws, wmt, _ = weights(w, mb)
        _, _, wrt, _ = weights(w, mb, recip=True)
        for form, masked in ways(mb):
            fa, fb = (xm, wmt) if form == 0 else (xr, wrt)
            for cname, cfg in variants(M, N, K, mb, form).items():
                if mb < 128 and not masked and cname != "prod":
                    continue
                run(f"mb{mb} f{form}{'m' if masked else 'd'} {cname}",
                    lambda: pg_gemm(xq, xs, fa, wq, ws, fb, mb, masked, form, config=cfg))


def fastest(cands):
    """(us, label, fn) of the fastest of [(label, fn)]."""
    best = None
    for label, fn in cands:
        try:
            t = graph_us(fn)
        except Exception as e:  # noqa: BLE001
            print(f"    {label}: FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue
        if best is None or t < best[0]:
            best = (t, label, fn)
    return best


def bench(names):
    """Per layer and M: production plain / per-row (the end-to-end kernels), then the macro
    block kernel at its fastest config for plain, per-row and every macro block (fastest form;
    form 3 brought nothing and dots of 32/64 k fall back to bf16 MFMAs, so neither runs here),
    and the no-load bound (form 4) from 1024 rows on. One JSON line per layer and M."""
    import json
    import os
    out = os.environ.get("BLOCK_SIZES_OUT", "../results/block_sizes/bench.jsonl")
    ms = [int(m) for m in os.environ.get("BLOCK_SIZES_MS", ",".join(map(str, MS))).split(",")]
    torch.manual_seed(0)
    for name in names:
        N, K = SHAPES[name]
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        pq, ps, _ = mbs_quantize(w, MBS_ROW, 1, False)
        rq, rs, rr, _ = weights(w, MBS_ROW)
        W = {(mb, r): weights(w, mb, recip=r) for mb in MBS for r in (False, True)}
        for M in ms:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            xq0, xs0, _ = mbs_quantize(x, MBS_ROW, 1, False)
            xq1, xs1, xr1 = mbs_quantize(x, MBS_ROW, 1, True, recip=True)
            rec = {"layer": name, "N": N, "K": K, "M": M, "prod": {
                "plain": {"t": graph_us(lambda: mbs_row_linear(x, pq, ps, None, act_mbs=False)),
                          "t2": graph_us(lambda: mbs_row_linear(x, pq, ps, None, act_mbs=False, one_kernel=False)),
                          "q": graph_us(lambda: mbs_quantize(x, MBS_ROW, 1, False)),
                          "g": graph_us(lambda: mbs_row_gemm(xq0, xs0, None, pq, ps, None))},
                "row": {"t": graph_us(lambda: mbs_row_linear(x, rq, rs, rr)),
                        "t2": graph_us(lambda: mbs_row_linear(x, rq, rs, rr, one_kernel=False)),
                        "q": graph_us(lambda: mbs_quantize(x, MBS_ROW, 1, True, recip=True)),
                        "g": graph_us(lambda: mbs_row_gemm(xq1, xs1, xr1, rq, rs, rr))}}}
            res = {}
            g, label, _ = fastest([(c, lambda cfg=cfg: pg_gemm(xq0, xs0, None, pq, ps, None, 0, config=cfg))
                                   for c, cfg in variants(M, N, K, 0).items()])
            res["plain"] = {"g": g, "how": label, "q": rec["prod"]["plain"]["q"], "t": rec["prod"]["plain"]["q"] + g}
            g, label, cfg_row = fastest([(c, lambda cfg=cfg: pg_gemm(xq1, xs1, xr1, rq, rs, rr, MBS_ROW, config=cfg))
                                         for c, cfg in variants(M, N, K, 0).items()])
            res["row"] = {"g": g, "how": label, "q": rec["prod"]["row"]["q"],
                          "t": graph_us(lambda: pg_gemm(*mbs_quantize(x, MBS_ROW, 1, True, recip=True), rq, rs, rr,
                                                        MBS_ROW, config=variants(M, N, K, 0)[label]))}
            for mb in MBS:
                xq, xs, xm = pg_quantize(x, mb)
                _, _, xr = pg_quantize(x, mb, recip=True)
                cands = []
                for form, masked in ways(mb):
                    if form == 3 or (mb < 128 and not masked):
                        continue
                    wq, ws, fb, _ = W[(mb, form >= 1)]
                    fa = xm if form == 0 else xr
                    for c, cfg in variants(M, N, K, mb, form).items():
                        cands.append(((form, masked, c), lambda cfg=cfg, fa=fa, fb=fb, form=form, masked=masked:
                                      pg_gemm(xq, xs, fa, wq, ws, fb, mb, masked, form, config=cfg)))
                g, (form, masked, c), _ = fastest(cands)
                cfg = variants(M, N, K, mb, form)[c]
                wq, ws, fb, _ = W[(mb, form >= 1)]
                q = graph_us(lambda: pg_quantize(x, mb, recip=form >= 1))
                t = graph_us(lambda: pg_gemm(*pg_quantize(x, mb, recip=form >= 1), wq, ws, fb, mb, masked, form,
                                             config=cfg))
                res[f"mb{mb}"] = {"g": g, "how": f"f{form}{'m' if masked else ''} {c}", "q": q, "t": t}
                if M >= 1024:
                    wq, ws, fb, _ = W[(mb, True)]
                    ideal = fastest([(c, lambda cfg=cfg: pg_gemm(xq, xs, xr, wq, ws, fb, mb, mb < 128, 4, config=cfg))
                                     for c, cfg in variants(M, N, K, mb, 2).items()])
                    res[f"mb{mb}"]["ideal"], res[f"mb{mb}"]["ideal_how"] = ideal[0], ideal[1]
            rec["mk"] = res
            cols = ("plain", "row", *(f"mb{mb}" for mb in MBS))
            print(f"{name:12s} {M:5d} | prod g {rec['prod']['plain']['g']:7.1f} {rec['prod']['row']['g']:7.1f} | g "
                  + " ".join(f"{res[c]['g']:7.1f}" for c in cols) + " | q "
                  + " ".join(f"{res[c]['q']:6.1f}" for c in cols) + " | t "
                  + " ".join(f"{res[c]['t']:7.1f}" for c in cols)
                  + (" | ideal " + " ".join(f"{res[f'mb{mb}']['ideal']:7.1f}" for mb in MBS) if M >= 1024 else "")
                  + " | " + "; ".join(f"{c}: {res[c]['how']}" for c in cols), flush=True)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "bench"
    if mode == "probe":
        probe(sys.argv[2], int(sys.argv[3]))
    else:
        names = sys.argv[2:] or list(SHAPES)
        globals()[mode](names)
