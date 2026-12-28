"""Macro block (per-group) MXFP4 MBS for dense layers on aiter's preshuffled MXFP4 layouts:
B preshuffled 16x16 (shuffle_weight) with shuffled E8M0 scales, A row-major with shuffled
scales from 32 rows on (row-major below). The GEMM keeps one accumulator: entering macro block
kb it is multiplied by ratio[kb] = f_kb / f_kb-1 of both sides (fp32; weights precompute it,
the activation quantization writes it) and the MFMAs add the block's partial product in place;
the epilogue multiplies by 1/f of the last macro block of the program's K range. Split-K
programs restart the chain and leave fp32 partials to _mbs_row_splitk_reduce_kernel.
Quantization is bit-identical to mbs_quant_ref / mbs_quantize (MBS-S activations). For a few
rows the GEMM can quantize x itself (pgf_linear_a16, configs marked A16), the same result
without the quantization kernel.

usage: python pg_fast.py check | bench [layer ...] | tune <out.jsonl> <layer> <variant> [M ...]
       | tune_a16 <out.jsonl> <layer> <variant> [M ...]"""
import functools
import json
import os
import sys

import torch
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW, _e8m0_even, _fp4_pack, _fp4_words, _has_fp4_cvt, _mbs_row_splitk_reduce_kernel, mbs_dequant, mbs_quant_ref,
    mbs_quantize, mbs_row_gemm, mbs_row_linear)
from vllm.triton_utils import tl, triton

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPES = {"qkv_proj": (6144, 4096), "o_proj": (4096, 4096), "gate_up_proj": (24576, 4096), "down_proj": (4096, 12288)}
MS = (1, 16, 128, 1024, 8192)
VARIANTS = {"plain": 0, "mbs256": 256, "mbs128": 128}
CONFIGS = os.environ.get("PGF_CONFIGS", f"{D}/results/block_sizes/pgf_configs.json")


@triton.jit
def _static_m(amax):
    """MBS-S mantissa: the top 8 mantissa bits of 6/amax (6/0 = inf has none)."""
    return (tl.math.div_rn(tl.zeros_like(amax) + 6.0, amax).to(tl.int32, bitcast=True) & 0x7F8000) >> 15


@triton.jit
def _pgf_quant_kernel(x_ptr, q_ptr, s_ptr, r_ptr, rcp_ptr, M, stride_xm, stride_qm, stride_sm, ld_r,
                      scale_rows, scale_ld, MB: tl.constexpr, NSUB: tl.constexpr, BLOCK_M: tl.constexpr,
                      SHUFFLE: tl.constexpr, USE_CVT: tl.constexpr):
    """BLOCK_M rows x NSUB macro blocks of MB k: MXFP4 of x times its MBS-S factor f per macro
    block, ratio[kb, row] = f_kb / f_kb-1 (f_-1 = 1) and rcp[kb, row] = 1/f_kb (fp32). Codes
    leave as 32-bit words (q_ptr [M, K/8] int32), as mbs_quantize stores them."""
    CHUNK: tl.constexpr = NSUB * MB
    pid_m = tl.program_id(0)
    kc = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = offs_m < M
    x_rows = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    x = tl.load(x_rows + (kc * CHUNK + tl.arange(0, CHUNK))[None, :], mask=row_ok[:, None],
                other=0.0).to(tl.float32).reshape(BLOCK_M, NSUB, MB)
    f = 1.0 + _static_m(tl.max(tl.abs(x), axis=2)).to(tl.float32) * (1.0 / 256.0)
    x_prev = tl.load(x_rows + (kc * CHUNK - MB + tl.arange(0, MB))[None, :],
                     mask=row_ok[:, None] & (kc > 0), other=0.0).to(tl.float32)
    f_p = 1.0 + _static_m(tl.max(tl.abs(x_prev), axis=1)).to(tl.float32) * (1.0 / 256.0)
    j = tl.arange(0, NSUB)
    if NSUB > 1:
        # f of the macro block before each one: an exact shift by one along the chunk
        shift = (j[:, None] + 1 == j[None, :]).to(tl.float32)
        f_prev = tl.where(j[None, :] == 0, f_p[:, None], tl.sum(f[:, :, None] * shift[None, :, :], axis=1))
    else:
        f_prev = f_p[:, None]
    r_offs = (kc * NSUB + j)[None, :] * ld_r + offs_m[:, None]
    tl.store(r_ptr + r_offs, tl.math.div_rn(f, f_prev), mask=row_ok[:, None])
    tl.store(rcp_ptr + r_offs, tl.math.div_rn(tl.zeros_like(f) + 1.0, f), mask=row_ok[:, None])
    xs = (x * f[:, :, None]).reshape(BLOCK_M, CHUNK // 32, 32)
    e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
    qx = (xs * ((127 - e) << 23).to(tl.float32, bitcast=True)[:, :, None]).reshape(BLOCK_M, CHUNK)
    q_words = _fp4_words(qx, BLOCK_M, CHUNK, USE_CVT)
    offs_qw = kc * (CHUNK // 8) + tl.arange(0, CHUNK // 8)
    tl.store(q_ptr + offs_m[:, None].to(tl.int64) * stride_qm + offs_qw[None, :],
             q_words.to(tl.int32, bitcast=True), mask=row_ok[:, None])
    e8m0 = tl.where(row_ok[:, None], e + 127, 0).to(tl.uint8)
    offs_b = kc * (CHUNK // 32) + tl.arange(0, CHUNK // 32)
    if SHUFFLE:
        r = offs_m[:, None]
        b = offs_b[None, :]
        s_offs = ((r % 32) // 16 + ((b % 8) // 4) * 2 + (r % 16) * 4 + (b % 4) * 64 + (b // 8) * 256
                  + (r // 32).to(tl.int64) * 32 * scale_ld)
        tl.store(s_ptr + s_offs, e8m0, mask=r < scale_rows)
    else:
        tl.store(s_ptr + offs_m[:, None].to(tl.int64) * stride_sm + offs_b[None, :], e8m0, mask=row_ok[:, None])


def pgf_quantize(x, mb):
    """Activation operand of pgf_gemm: {q [M, K/2], s (shuffled from 32 rows on), shuffled,
    ratio, rcp [K/mb, round_up(M, 16)] fp32}."""
    M, K = x.shape
    shuffle = M >= 32
    q = torch.empty(M, K // 2, dtype=torch.uint8, device=x.device)
    if shuffle:
        scale_ld, rows = triton.cdiv(K // 32, 8) * 8, triton.cdiv(M, 32) * 32
        s = torch.empty(triton.cdiv(M, 256) * 256, scale_ld, dtype=torch.uint8, device=x.device)
    else:
        scale_ld, rows = K // 32, M
        s = torch.empty(M, K // 32, dtype=torch.uint8, device=x.device)
    ld_r = triton.cdiv(M, 16) * 16
    r = torch.empty(2, K // mb, ld_r, dtype=torch.float32, device=x.device)
    nsub = max(1, min(512 // mb, K // mb))
    chunk = nsub * mb
    block_m = min(32, triton.next_power_of_2(rows))
    while block_m > 8 and triton.cdiv(rows, block_m) * (K // chunk) < 512:
        block_m //= 2
    num_warps = 4 if block_m * chunk >= 4096 else (2 if block_m * chunk >= 1024 else 1)
    qw = q.view(torch.int32)
    _pgf_quant_kernel[(triton.cdiv(rows, block_m), K // chunk)](
        x, qw, s, r[0], r[1], M, x.stride(0), qw.stride(0), s.stride(0), ld_r, rows, scale_ld,
        MB=mb, NSUB=nsub, BLOCK_M=block_m, SHUFFLE=shuffle, USE_CVT=_has_fp4_cvt(), num_warps=num_warps)
    return {"q": q, "s": s, "shuffled": shuffle, "ratio": r[0], "rcp": r[1]}


def preshuffle_b(q):
    """aiter's shuffle_weight(layout=(16, 16)) of fp4x2 bytes [N, K/2]."""
    N, Kp = q.shape
    return q.view(N // 16, 16, Kp // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous().view(N, Kp)


def shuffle_scales(s):
    """E8M0 scales [R, K/32] -> aiter's shuffled layout [round_up(R, 256), round_up(K/32, 8)]."""
    R, nb = s.shape
    ld = triton.cdiv(nb, 8) * 8
    out = torch.zeros(triton.cdiv(R, 256) * 256 * ld, dtype=torch.uint8, device=s.device)
    r = torch.arange(R, device=s.device)[:, None]
    b = torch.arange(nb, device=s.device)[None, :]
    offs = (r % 32) // 16 + ((b % 8) // 4) * 2 + (r % 16) * 4 + (b % 4) * 64 + (b // 8) * 256 + (r // 32) * 32 * ld
    out[offs.reshape(-1)] = s.reshape(-1)
    return out.view(-1, ld)


def pgf_weight(q, s, m=None):
    """Weight operand of pgf_gemm from (q, s, m) of mbs_quant_ref; m None: plain MXFP4."""
    out = {"q": preshuffle_b(q), "s": shuffle_scales(s), "ratio": None, "rcp": None}
    if m is not None:
        f = 1.0 + m.float() / 256.0
        ratio = f.clone()
        ratio[:, 1:] = f[:, 1:] / f[:, :-1]
        out["ratio"], out["rcp"] = ratio.t().contiguous(), (1.0 / f).t().contiguous()
    return out


@triton.jit
def _pid_grouped(pid, num_pid_m, num_pid_n, GROUP_M: tl.constexpr):
    group = GROUP_M * num_pid_n
    first_m = (pid // group) * GROUP_M
    size_m = tl.minimum(num_pid_m - first_m, GROUP_M)
    return first_m + (pid % group) % size_m, (pid % group) // size_m


@triton.jit
def _unshuffle_scales(s, ROWS: tl.constexpr, KS: tl.constexpr):
    """[ROWS/32, KS*32] bytes of shuffled E8M0 scales -> [ROWS, KS]."""
    return s.reshape(ROWS // 32, KS // 8, 4, 16, 2, 2, 1).permute(0, 5, 3, 1, 4, 2, 6).reshape(ROWS, KS)


@triton.jit
def _unshuffle_b(b, BLOCK_N: tl.constexpr, KH: tl.constexpr):
    """[BLOCK_N/16, KH*16] preshuffled fp4x2 bytes -> [KH, BLOCK_N] (K-major operand)."""
    return b.reshape(1, BLOCK_N // 16, KH // 32, 2, 16, 16).permute(0, 1, 4, 2, 3, 5).reshape(BLOCK_N, KH).trans(1, 0)


@triton.jit
def _half_scale_offsets(H: tl.constexpr):
    """Byte offsets, inside one 32-row x 256-k block of shuffled scales, of the 128 scales of
    k half H, ordered (k block % 4, row % 16, row / 16)."""
    i = tl.arange(0, 128)
    return (i // 32) * 64 + ((i // 2) % 16) * 4 + H * 2 + (i % 2)


@triton.jit
def _half_scales_to_rows(s, ROWS: tl.constexpr):
    """[ROWS/32, 128] half-stage scales -> [ROWS, 4]."""
    return s.reshape(ROWS // 32, 4, 16, 2).permute(0, 3, 2, 1).reshape(ROWS, 4)


@triton.jit(do_not_specialize=["M"])
def _pgf_gemm_kernel(a_ptr, as_ptr, ra_ptr, rca_ptr, b_ptr, bs_ptr, rb_ptr, rcb_ptr, c_ptr, M, N,
                     stride_am, stride_asm, stride_rak, stride_bn16, stride_bsn, stride_rbk, stride_ck, stride_cm,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
                     MB: tl.constexpr, A_MBS: tl.constexpr, B_MBS: tl.constexpr, A_SCALE_SHUFFLED: tl.constexpr,
                     NUM_KSPLIT: tl.constexpr, SPLITK: tl.constexpr, PREFETCH: tl.constexpr,
                     A_BF16: tl.constexpr = False, USE_CVT: tl.constexpr = True):
    """C = A B^T over SPLITK k per program, as BLOCK_K/CH scaled-MFMA dots of CH = min(MB,
    BLOCK_K) k per iteration (macro blocks longer than BLOCK_K rescale on their first iteration
    only). ratio / rcp are [K/MB, ld] fp32. PREFETCH (CH = MB, BLOCK_K <= 2 MB) loads the ratios
    one iteration ahead. A_BF16: A is x [M, K] (16-bit), quantized per macro block in registers
    with the arithmetic of _pgf_quant_kernel (MB <= BLOCK_K)."""
    CH: tl.constexpr = min(MB, BLOCK_K)
    NCH: tl.constexpr = BLOCK_K // CH
    ITERS_PER_MB: tl.constexpr = MB // BLOCK_K if MB > BLOCK_K else 1
    tl.static_assert(CH % 128 == 0, "dot chunks are whole MFMA K steps")
    if CH == 128:
        tl.static_assert(NCH % 2 == 0, "MB = 128 needs BLOCK_K % 256 == 0")
    tl.assume(stride_am > 0)
    tl.assume(stride_asm > 0)
    tl.assume(stride_bn16 > 0)
    tl.assume(stride_bsn > 0)
    tl.assume(stride_cm > 0)
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if NUM_KSPLIT == 1:
        pid_k = 0
        pid_m, pid_n = _pid_grouped(pid, num_pid_m, num_pid_n, GROUP_M)
    else:
        pid_k = pid % NUM_KSPLIT
        pid_m, pid_n = _pid_grouped(pid // NUM_KSPLIT, num_pid_m, num_pid_n, GROUP_M)
    k0 = pid_k * SPLITK
    kb0 = pid_k * (SPLITK // MB)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok = rows < M
    col_ok = cols < N
    offs_am = rows % M
    offs_bn16 = (pid_n * (BLOCK_N // 16) + tl.arange(0, BLOCK_N // 16)) % (N // 16)
    offs_bsn = (pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)) % tl.cdiv(N, 32)
    if A_BF16:
        tl.static_assert(A_MBS and ITERS_PER_MB == 1 and not A_SCALE_SHUFFLED)
        a_ptrs = a_ptr + offs_am[:, None].to(tl.int64) * stride_am + (k0 + tl.arange(0, CH))[None, :]
        # the first ratio of a K range multiplies the zero accumulator
        f_prev = tl.full((BLOCK_M,), 1.0, tl.float32)
    else:
        a_ptrs = a_ptr + offs_am[:, None].to(tl.int64) * stride_am + (k0 // 2 + tl.arange(0, CH // 2))[None, :]
    b_ptrs = b_ptr + offs_bn16[:, None].to(tl.int64) * stride_bn16 + (k0 * 8 + tl.arange(0, CH * 8))[None, :]
    # shuffled scales: a 32-row group holds 256 bytes per 256-k stage; a 128-k dot reads one
    # interleaved half of a stage (_half_scale_offsets)
    if CH == 128:
        bs_ptrs = bs_ptr + offs_bsn[:, None].to(tl.int64) * stride_bsn + k0
    else:
        bs_ptrs = bs_ptr + offs_bsn[:, None].to(tl.int64) * stride_bsn + (k0 + tl.arange(0, CH))[None, :]
    if A_SCALE_SHUFFLED:
        offs_asm = (pid_m * (BLOCK_M // 32) + tl.arange(0, BLOCK_M // 32)) % tl.cdiv(M, 32)
        if CH == 128:
            as_ptrs = as_ptr + offs_asm[:, None].to(tl.int64) * stride_asm + k0
        else:
            as_ptrs = as_ptr + offs_asm[:, None].to(tl.int64) * stride_asm + (k0 + tl.arange(0, CH))[None, :]
    else:
        as_ptrs = as_ptr + offs_am[:, None].to(tl.int64) * stride_asm + (k0 // 32 + tl.arange(0, CH // 32))[None, :]
    # rows (cols) past M (N) take the factors of a valid one: their outputs are not stored
    ra_ptrs = ra_ptr + offs_am
    rb_ptrs = rb_ptr + cols % N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_iter: tl.constexpr = SPLITK // BLOCK_K
    if PREFETCH:
        tl.static_assert(NCH <= 2 and ITERS_PER_MB == 1)
        if not A_BF16:
            pa0 = tl.load(ra_ptrs + kb0 * stride_rak)
        pb0 = tl.load(rb_ptrs + kb0 * stride_rbk)
        if not A_BF16:
            pa1 = tl.load(ra_ptrs + (kb0 + NCH - 1) * stride_rak)
        pb1 = tl.load(rb_ptrs + (kb0 + NCH - 1) * stride_rbk)
    for i in range(n_iter):
        if PREFETCH:
            cb0, cb1 = pb0, pb1
            kn = kb0 + tl.minimum(i + 1, n_iter - 1) * NCH
            if not A_BF16:
                ca0, ca1 = pa0, pa1
                pa0 = tl.load(ra_ptrs + kn * stride_rak)
            pb0 = tl.load(rb_ptrs + kn * stride_rbk)
            if not A_BF16:
                pa1 = tl.load(ra_ptrs + (kn + NCH - 1) * stride_rak)
            pb1 = tl.load(rb_ptrs + (kn + NCH - 1) * stride_rbk)
        for j in tl.static_range(NCH):
            if A_BF16:
                xa = tl.load(a_ptrs + j * CH).to(tl.float32)
                f = 1.0 + _static_m(tl.max(tl.abs(xa), axis=1)).to(tl.float32) * (1.0 / 256.0)
                xs = (xa * f[:, None]).reshape(BLOCK_M, CH // 32, 32)
                e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
                a = _fp4_pack((xs * ((127 - e) << 23).to(tl.float32, bitcast=True)[:, :, None]).reshape(BLOCK_M, CH),
                              BLOCK_M, CH, USE_CVT)
                a_s = (e + 127).to(tl.uint8)
                ra_x = tl.math.div_rn(f, f_prev)
                f_prev = f
            else:
                a = tl.load(a_ptrs + j * (CH // 2))
            b = _unshuffle_b(tl.load(b_ptrs + j * (CH * 8)), BLOCK_N, CH // 2)
            if CH == 128:
                soff = (j // 2) * 256 + _half_scale_offsets(j % 2)[None, :]
                bs = _half_scales_to_rows(tl.load(bs_ptrs + soff), BLOCK_N)
                if A_SCALE_SHUFFLED:
                    a_s = _half_scales_to_rows(tl.load(as_ptrs + soff), BLOCK_M)
                elif not A_BF16:
                    a_s = tl.load(as_ptrs + j * 4)
            else:
                bs = _unshuffle_scales(tl.load(bs_ptrs + j * CH), BLOCK_N, CH // 32)
                if A_SCALE_SHUFFLED:
                    a_s = _unshuffle_scales(tl.load(as_ptrs + j * CH), BLOCK_M, CH // 32)
                elif not A_BF16:
                    a_s = tl.load(as_ptrs + j * (CH // 32))
            if (A_MBS or B_MBS) and ITERS_PER_MB == 1:
                kb = kb0 + i * NCH + j
                if PREFETCH:
                    rb = cb0 if j == 0 else cb1
                    if not A_BF16:
                        ra = ca0 if j == 0 else ca1
                else:
                    if not A_BF16:
                        ra = tl.load(ra_ptrs + kb * stride_rak)
                    rb = tl.load(rb_ptrs + kb * stride_rbk)
                if A_BF16:
                    ra = ra_x
                if A_MBS and B_MBS:
                    r = ra[:, None] * rb[None, :]
                elif A_MBS:
                    r = ra[:, None]
                else:
                    r = rb[None, :]
                acc = tl.dot_scaled(a, a_s, "e2m1", b, bs, "e2m1", acc * r)
            else:
                # compile-time condition around a run-time one; they cannot merge
                if (A_MBS or B_MBS) and ITERS_PER_MB > 1:  # noqa: SIM102
                    if i % ITERS_PER_MB == 0:
                        kb = kb0 + i // ITERS_PER_MB
                        if A_MBS:
                            acc = acc * tl.load(ra_ptrs + kb * stride_rak)[:, None]
                        if B_MBS:
                            acc = acc * tl.load(rb_ptrs + kb * stride_rbk)[None, :]
                acc = tl.dot_scaled(a, a_s, "e2m1", b, bs, "e2m1", acc)
        a_ptrs += BLOCK_K if A_BF16 else BLOCK_K // 2
        b_ptrs += BLOCK_K * 8
        bs_ptrs += BLOCK_K
        if A_SCALE_SHUFFLED:
            as_ptrs += BLOCK_K
        else:
            as_ptrs += BLOCK_K // 32
    kb_last = kb0 + SPLITK // MB - 1
    if A_BF16:
        acc = acc * tl.math.div_rn(tl.full((BLOCK_M,), 1.0, tl.float32), f_prev)[:, None]
    elif A_MBS:
        acc = acc * tl.load(rca_ptr + kb_last * stride_rak + offs_am)[:, None]
    if B_MBS:
        acc = acc * tl.load(rcb_ptr + kb_last * stride_rbk + cols % N)[None, :]
    c_ptrs = c_ptr + pid_k * stride_ck + rows[:, None].to(tl.int64) * stride_cm + cols[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.type.element_ty), mask=row_ok[:, None] & col_ok[None, :])


DEFAULT = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 256, "GROUP_M": 4, "num_warps": 4, "num_stages": 2,
           "waves_per_eu": 2, "matrix_instr_nonkdim": 16, "NUM_KSPLIT": 1, "PREFETCH": False}


def pgf_gemm(A, W, mb, config=None, out_dtype=torch.bfloat16):
    """[M, N] = A W^T for operands of pgf_quantize / pgf_weight (A or W without ratios: that
    side plain). mb: macro block (any value when neither side has factors)."""
    M, Kp = A["q"].shape
    N, K = W["q"].shape[0], 2 * Kp
    cfg = dict(DEFAULT, **(config or {}))
    a_mbs, b_mbs = A.get("ratio") is not None, W["ratio"] is not None
    mb = mb if (a_mbs or b_mbs) else max(cfg["BLOCK_K"], 256)
    ksplit = cfg["NUM_KSPLIT"]
    splitk = K // ksplit
    assert K % ksplit == 0 and splitk % max(mb, cfg["BLOCK_K"], 256) == 0, (K, mb, cfg)
    assert N % 32 == 0 and (not A["shuffled"] or cfg["BLOCK_M"] >= 32), (N, cfg)
    a_s = A["s"].view(-1, A["s"].shape[-1] * 32) if A["shuffled"] else A["s"]
    b_s = W["s"].view(-1, W["s"].shape[-1] * 32)
    b_q = W["q"].view(N // 16, -1)
    out = torch.empty(M, N, dtype=out_dtype, device=b_q.device)
    c = out if ksplit == 1 else torch.empty(ksplit, M, N, dtype=torch.float32, device=b_q.device)
    ra, rca = (A["ratio"], A["rcp"]) if a_mbs else (out, out)
    rb, rcb = (W["ratio"], W["rcp"]) if b_mbs else (out, out)
    grid = (ksplit * triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
    _pgf_gemm_kernel[grid](
        A["q"], a_s, ra, rca, b_q, b_s, rb, rcb, c, M, N,
        A["q"].stride(0), a_s.stride(0), ra.stride(0) if a_mbs else 0, b_q.stride(0), b_s.stride(0),
        rb.stride(0) if b_mbs else 0, 0 if ksplit == 1 else c.stride(0), c.stride(-2),
        BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"], GROUP_M=cfg["GROUP_M"], MB=mb,
        A_MBS=a_mbs, B_MBS=b_mbs, A_SCALE_SHUFFLED=A["shuffled"], NUM_KSPLIT=ksplit, SPLITK=splitk,
        PREFETCH=cfg["PREFETCH"] and (a_mbs or b_mbs),
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"], waves_per_eu=cfg["waves_per_eu"],
        matrix_instr_nonkdim=cfg["matrix_instr_nonkdim"])
    if ksplit > 1:
        _mbs_row_splitk_reduce_kernel[(triton.cdiv(M, 16), triton.cdiv(N, 64))](
            c, out, c, c, c, M, N, c.stride(0), c.stride(1), out.stride(0), BLOCK_M=16, BLOCK_N=64,
            KSPLIT=ksplit, MAX_KSPLIT=triton.next_power_of_2(ksplit), ACT_F=False, W_F=False, HAS_BIAS=False,
            A_RECIP=False, W_RECIP=False)
    return out


def pgf_linear_a16(x, W, mb, config, out_dtype=None):
    """pgf_linear in one kernel (for a few rows): each program quantizes its BLOCK_M rows of x
    itself (rows past M repeat valid ones), bit-identical to pgf_quantize + pgf_gemm."""
    cfg = dict(DEFAULT, **config)
    M, K = x.shape
    N = W["q"].shape[0]
    ksplit = cfg["NUM_KSPLIT"]
    splitk = K // ksplit
    assert x.stride(1) == 1 and W["ratio"] is not None and mb <= cfg["BLOCK_K"], (mb, cfg)
    assert K % ksplit == 0 and splitk % max(cfg["BLOCK_K"], 256) == 0 and N % 32 == 0, (K, N, cfg)
    out = torch.empty(M, N, dtype=out_dtype or x.dtype, device=x.device)
    c = out if ksplit == 1 else torch.empty(ksplit, M, N, dtype=torch.float32, device=x.device)
    b_q, b_s = W["q"].view(N // 16, -1), W["s"].view(-1, W["s"].shape[-1] * 32)
    grid = (ksplit * triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
    _pgf_gemm_kernel[grid](
        x, x, x, x, b_q, b_s, W["ratio"], W["rcp"], c, M, N,
        x.stride(0), 1, 0, b_q.stride(0), b_s.stride(0), W["ratio"].stride(0), 0 if ksplit == 1 else c.stride(0),
        c.stride(-2), BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"], GROUP_M=1, MB=mb,
        A_MBS=True, B_MBS=True, A_SCALE_SHUFFLED=False, NUM_KSPLIT=ksplit, SPLITK=splitk, PREFETCH=cfg["PREFETCH"],
        A_BF16=True, USE_CVT=_has_fp4_cvt(), num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
        waves_per_eu=cfg["waves_per_eu"], matrix_instr_nonkdim=cfg["matrix_instr_nonkdim"])
    if ksplit > 1:
        _mbs_row_splitk_reduce_kernel[(triton.cdiv(M, 16), triton.cdiv(N, 64))](
            c, out, c, c, c, M, N, c.stride(0), c.stride(1), out.stride(0), BLOCK_M=16, BLOCK_N=64,
            KSPLIT=ksplit, MAX_KSPLIT=triton.next_power_of_2(ksplit), ACT_F=False, W_F=False, HAS_BIAS=False,
            A_RECIP=False, W_RECIP=False)
    return out


@functools.cache
def _table():
    """{(variant, N, K): (sorted tuned Ms, configs)} from CONFIGS."""
    if not os.path.exists(CONFIGS):
        return {}
    raw = json.load(open(CONFIGS))
    out = {}
    for key, by_m in raw.items():
        v, n, k = key.split("|")
        ms = sorted(int(m) for m in by_m)
        out[(v, int(n), int(k))] = (ms, [{c: x for c, x in by_m[str(m)].items() if c != "us"} for m in ms])
    return out


def fit_config(cfg, M, tuned_m):
    """A config tuned at tuned_m rows, for M rows: two-kernel BLOCK_M >= 32 from 32 rows on
    (shuffled activation scales); one-kernel (A16) BLOCK_M grown to M past tuned_m, up to 16,
    since every program along M reads all of its weight columns."""
    cfg = dict(cfg)
    if cfg.get("A16"):
        if M > tuned_m:
            cfg["BLOCK_M"] = max(cfg["BLOCK_M"], min(triton.next_power_of_2(M), 16))
    elif M >= 32:
        cfg["BLOCK_M"] = max(cfg["BLOCK_M"], 32)
    return cfg


def select_config(M, N, K, mb):
    """Tuned config of the smallest tuned M >= M (the largest past the table) for the variant
    and shape (A16: the one-kernel path), through fit_config."""
    entry = _table().get((f"mbs{mb}" if mb else "plain", N, K))
    if entry is None:
        return fit_config(DEFAULT, M, M)
    ms, cfgs = entry
    i = min(next((i for i, m in enumerate(ms) if m >= M), len(ms) - 1), len(ms) - 1)
    return fit_config(cfgs[i], M, ms[i])


def pgf_linear(x, W, mb, config=None):
    """y = x W^T: MBS-S activation quantization per macro block of mb k, then pgf_gemm (or both
    in one kernel where the config says A16)."""
    cfg = config or select_config(x.shape[0], W["q"].shape[0], x.shape[1], mb)
    if cfg.get("A16"):
        return pgf_linear_a16(x, W, mb, cfg)
    return pgf_gemm(pgf_quantize(x, mb), W, mb, cfg, x.dtype)


def _unshuffle_s(s, R, K):
    nb = K // 32
    ld = triton.cdiv(nb, 8) * 8
    r = torch.arange(R, device=s.device)[:, None]
    b = torch.arange(nb, device=s.device)[None, :]
    return s.reshape(-1)[(r % 32) // 16 + ((b % 8) // 4) * 2 + (r % 16) * 4 + (b % 4) * 64 + (b // 8) * 256
                         + (r // 32) * 32 * ld]


def check():
    """Quantization bit-exact against mbs_quant_ref; GEMM against the fp32 dequantized product
    over tile shapes, K steps and split-K."""
    torch.manual_seed(0)
    cfgs = [dict(BLOCK_M=16, BLOCK_N=64, BLOCK_K=512, num_warps=2), dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=1024),
            dict(BLOCK_M=16, BLOCK_N=64, BLOCK_K=256, NUM_KSPLIT=4), dict(BLOCK_M=32, BLOCK_N=128, BLOCK_K=512),
            dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=256, NUM_KSPLIT=2), dict(BLOCK_M=128, BLOCK_N=256, BLOCK_K=256,
                                                                           matrix_instr_nonkdim=32, waves_per_eu=1),
            dict(BLOCK_M=256, BLOCK_N=128, BLOCK_K=256, num_warps=8, num_stages=3),
            dict(BLOCK_M=16, BLOCK_N=64, BLOCK_K=256, PREFETCH=True),
            dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=256, NUM_KSPLIT=2, PREFETCH=True),
            dict(BLOCK_M=128, BLOCK_N=256, BLOCK_K=256, waves_per_eu=1, PREFETCH=True)]
    a16_cfgs = [dict(DEFAULT, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_KSPLIT=ks, PREFETCH=pre, num_warps=nw)
                for bm, bn, bk, ks, pre, nw in ((1, 32, 512, 4, False, 2), (4, 128, 256, 4, True, 2),
                                                (16, 64, 1024, 1, False, 4), (2, 64, 512, 8, True, 2))]
    for name in ("o_proj", "down_proj"):
        N, K = SHAPES[name]
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        for mb in (128, 256):
            wq, ws, wm = mbs_quant_ref(w, mb, 16, True, grid="octave")
            W = pgf_weight(wq, ws, wm)
            Wp = pgf_weight(*mbs_quant_ref(w, mb, 1, False)[:2])
            wd = mbs_dequant(wq, ws, wm, mb)
            for M in (1, 16, 37, 300):
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                x[:, ::97] *= 30
                xq, xs, xm = mbs_quant_ref(x, mb, 1)
                A = pgf_quantize(x, mb)
                f = 1.0 + xm.float() / 256.0
                ratio = f.clone()
                ratio[:, 1:] = f[:, 1:] / f[:, :-1]
                s = _unshuffle_s(A["s"], M, K) if A["shuffled"] else A["s"]
                qok = (torch.equal(A["q"], xq) and torch.equal(s, xs) and torch.equal(A["ratio"][:, :M], ratio.t())
                       and torch.equal(A["rcp"][:, :M], (1.0 / f).t()))
                ref = mbs_dequant(xq, xs, xm, mb) @ wd.t()
                xp = mbs_quant_ref(x, mb, 1, False)
                ref_p = mbs_dequant(*xp, mb) @ mbs_dequant(*mbs_quant_ref(w, mb, 1, False), mb).t()
                Ap = {"q": xp[0], "s": shuffle_scales(xp[1]) if M >= 32 else xp[1], "shuffled": M >= 32}
                errs = []
                for cfg in cfgs:
                    ks = cfg.get("NUM_KSPLIT", 1)
                    if (M >= 32 and cfg["BLOCK_M"] < 32) or K % ks or (K // ks) % max(mb, cfg["BLOCK_K"], 256) or (
                            cfg.get("PREFETCH") and cfg["BLOCK_K"] > 2 * mb):
                        continue
                    out = pgf_gemm(A, W, mb, cfg, torch.float32)
                    out_p = pgf_gemm(Ap, Wp, 0, cfg, torch.float32)
                    errs.append(max(((out - ref).norm() / ref.norm()).item(), ((out_p - ref_p).norm() / ref_p.norm()).item()))
                one_ok = all(torch.equal(pgf_linear_a16(x, W, mb, cfg, torch.float32),
                                         pgf_gemm(A, W, mb, dict(cfg, BLOCK_M=32 if M >= 32 else 16), torch.float32))
                             for cfg in a16_cfgs if K % (cfg["NUM_KSPLIT"] * cfg["BLOCK_K"]) == 0
                             and mb <= cfg["BLOCK_K"] and not (cfg["PREFETCH"] and cfg["BLOCK_K"] > 2 * mb))
                print(f"{name:10s} mb={mb} M={M:4d} quant==ref {qok}  max rel err {max(errs):.1e} over {len(errs)} configs"
                      f"  one kernel == two {one_ok}", flush=True)


def bench(names):
    """Per layer and M: production plain and per-row (GEMM; quant + GEMM), then this kernel's
    plain / mbs256 / mbs128 at their tuned configs. One JSON line per layer and M."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bench_moe import graph_us
    out = os.environ.get("PGF_BENCH_OUT", f"{D}/results/block_sizes/pgf_bench.jsonl")
    ms = [int(m) for m in os.environ.get("PGF_MS", ",".join(map(str, MS))).split(",")]
    torch.manual_seed(0)
    for name in names:
        N, K = SHAPES[name]
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        pq, ps, _ = mbs_quantize(w, MBS_ROW, 1, False)
        Ws = {0: pgf_weight(*mbs_quant_ref(w, 128, 1, False)[:2])}
        for mb in (128, 256):
            Ws[mb] = pgf_weight(*mbs_quant_ref(w, mb, 16, True, grid="octave"))
        for M in ms:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            xq0, xs0, _ = mbs_quantize(x, MBS_ROW, 1, False)
            rec = {"layer": name, "N": N, "K": K, "M": M,
                   "prod_plain": {"g": graph_us(lambda: mbs_row_gemm(xq0, xs0, None, pq, ps, None)),
                                  "t": graph_us(lambda: mbs_row_linear(x, pq, ps, None, act_mbs=False))}}
            for v, mb in VARIANTS.items():
                cfg = select_config(M, N, K, mb)
                if cfg.get("A16"):
                    rec[v] = {"g": None, "q": None, "t": graph_us(lambda: pgf_linear(x, Ws[mb], mb, cfg)), "cfg": cfg}
                    continue
                if mb:
                    A = pgf_quantize(x, mb)
                    q = graph_us(lambda: pgf_quantize(x, mb))
                else:
                    xp = mbs_quant_ref(x, 128, 1, False)
                    A = {"q": xp[0], "s": shuffle_scales(xp[1]) if M >= 32 else xp[1], "shuffled": M >= 32}
                    q = rec["prod_plain"]["t"] - rec["prod_plain"]["g"]
                g = graph_us(lambda: pgf_gemm(A, Ws[mb], mb, cfg))
                rec[v] = {"g": g, "q": q, "t": graph_us(lambda: pgf_linear(x, Ws[mb], mb, cfg)) if mb else q + g,
                          "cfg": cfg}
            p = rec["prod_plain"]
            print(f"{name:12s} {M:5d} prod plain g {p['g']:7.1f} t {p['t']:7.1f} | "
                  + " | ".join(f"{v} g " + (f"{rec[v]['g']:7.1f} ({rec[v]['g'] / p['g']:.2f}x)" if rec[v]["g"]
                                            else "one kernel") + f" t {rec[v]['t']:7.1f} ({rec[v]['t'] / p['t']:.2f}x)"
                               for v in VARIANTS), flush=True)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")


def candidates(M):
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, waves_per_eu, num_stages, nonkdim, GROUP_M)."""
    if M <= 16:
        out = [(16, bn, bk, nw, wpe, 2, 16, 1) for bn in (32, 64, 128) for bk in (256, 512, 1024)
               for nw in (2, 4) for wpe in (1, 2)]
    elif M <= 32:
        out = [(bm, bn, bk, nw, wpe, 2, 16, 1) for bm in (16, 32) for bn in (32, 64, 128)
               for bk in (256, 512, 1024) for nw in (2, 4) for wpe in (1, 2)]
    elif M <= 128:
        out = [(bm, bn, bk, 4, wpe, 2, 16, gm) for bm in (32, 64) for bn in (64, 128, 256)
               for bk in (256, 512) for wpe in (1, 2) for gm in (1, 4)]
    elif M <= 512:
        out = [(bm, bn, 256, nw, wpe, st, 16, 4) for bm, bn, nw in ((64, 128, 4), (64, 256, 4), (128, 64, 4),
                                                                   (128, 128, 4), (128, 256, 4), (64, 64, 4))
               for wpe in (1, 2) for st in (2, 3)]
        out += [(bm, bn, 512, 4, wpe, 2, 16, 4) for bm, bn in ((64, 128), (128, 128)) for wpe in (1, 2)]
    else:
        out = [(bm, bn, 256, nw, wpe, st, nk, 4) for bm, bn, nw in ((64, 256, 4), (128, 128, 4), (128, 256, 4),
                                                                   (256, 128, 8), (256, 256, 8), (128, 256, 8))
               for wpe in (1, 2) for st in (2, 3) for nk in (16, 32)]
    # 256 x 256 tiles with 3 stages crash the LLVM backend
    return [dict(BLOCK_M=c[0], BLOCK_N=c[1], BLOCK_K=c[2], num_warps=c[3], waves_per_eu=c[4], num_stages=c[5],
                 matrix_instr_nonkdim=c[6], GROUP_M=c[7], NUM_KSPLIT=1, PREFETCH=False) for c in out
            if not (c[0] == c[1] == 256 and c[5] == 3)]


def tune(out, name, variant, ms):
    """Fastest config per M (the candidates, then split-K 2/4/8 of the best four from M <= 128),
    appended to `out` (JSONL) per M; configs that fail to compile or run are skipped."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bench_moe import graph_us
    torch.manual_seed(0)
    N, K = SHAPES[name]
    mb = VARIANTS[variant]
    w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
    W = pgf_weight(*mbs_quant_ref(w, mb, 1)) if mb else pgf_weight(*mbs_quant_ref(w, 128, 1, False)[:2])
    for M in ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        if mb:
            A = pgf_quantize(x, mb)
        else:
            xp = mbs_quant_ref(x, 128, 1, False)
            A = {"q": xp[0], "s": shuffle_scales(xp[1]) if M >= 32 else xp[1], "shuffled": M >= 32}
        res = []

        def run(cfg):
            if K % max(mb, cfg["BLOCK_K"]) or (mb == 128 and cfg["BLOCK_K"] % 256) or (
                    cfg["PREFETCH"] and (K // cfg["NUM_KSPLIT"]) // cfg["BLOCK_K"] < 2) or (
                    (K // cfg["NUM_KSPLIT"]) % max(mb, cfg["BLOCK_K"], 256)) or (M >= 32 and cfg["BLOCK_M"] < 32):
                return
            try:
                res.append((graph_us(lambda: pgf_gemm(A, W, mb, cfg)), cfg))
            except Exception as e:  # noqa: BLE001
                print(f"skip {cfg}: {type(e).__name__} {str(e)[:100]}", flush=True)

        for cfg in candidates(M):
            run(cfg)
            if mb and mb <= cfg["BLOCK_K"] <= 2 * mb:
                run(dict(cfg, PREFETCH=True))
        if M <= 128:
            for _, cfg in sorted(res, key=lambda t: t[0])[:4]:
                for ks in (2, 4, 8):
                    run(dict(cfg, NUM_KSPLIT=ks))
        us, cfg = min(res, key=lambda t: t[0])
        rec = {"variant": variant, "layer": name, "N": N, "K": K, "M": M, "us": round(us, 2), "cfg": cfg}
        print(json.dumps(rec), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")


def tune_a16(out, name, variant, ms):
    """One-kernel configs per M: the candidates of M <= 16 and split-K at BLOCK_M 4 (16 from 32
    rows on), then the other BLOCK_M of 1 to max(M, 16) for the best five; appended to `out`
    (with A16) only where faster than the two kernels at the tuned config (quantization
    included)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bench_moe import graph_us
    torch.manual_seed(0)
    N, K = SHAPES[name]
    mb = VARIANTS[variant]
    w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
    W = pgf_weight(*mbs_quant_ref(w, mb, 1))
    for M in ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        two = select_config(M, N, K, mb)
        if two.get("A16"):
            raise ValueError(f"{variant} {name} M={M}: the table already has a one-kernel config")
        t_two = graph_us(lambda: pgf_gemm(pgf_quantize(x, mb), W, mb, two, x.dtype))
        res = []

        def run(cfg):
            if cfg["BLOCK_K"] < mb or K % (cfg["NUM_KSPLIT"] * cfg["BLOCK_K"]) or (
                    cfg["PREFETCH"] and (cfg["BLOCK_K"] > 2 * mb or K // cfg["NUM_KSPLIT"] // cfg["BLOCK_K"] < 2)):
                return
            try:
                res.append((graph_us(lambda: pgf_linear_a16(x, W, mb, cfg)), cfg))
            except Exception as e:  # noqa: BLE001
                print(f"skip {cfg}: {type(e).__name__} {str(e)[:100]}", flush=True)

        bm0 = 4 if M < 32 else 16
        for cfg in candidates(16):
            for ks in (1, 2, 4, 8):
                for pre in (False, True):
                    run(dict(cfg, BLOCK_M=bm0, NUM_KSPLIT=ks, PREFETCH=pre))
        for _, cfg in sorted(res, key=lambda t: t[0])[:5]:
            for bm in (1, 2, 4, 8, 16, 32):
                if bm != bm0 and bm <= max(M, 16):
                    run(dict(cfg, BLOCK_M=bm))
        us, cfg = min(res, key=lambda t: t[0])
        print(f"{variant} {name} M={M}: two kernels {t_two:.1f} us, one kernel {us:.1f} us {cfg}", flush=True)
        if us < t_two:
            rec = {"variant": variant, "layer": name, "N": N, "K": K, "M": M, "us": round(us, 2),
                   "cfg": dict(cfg, A16=True)}
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        check()
    elif mode == "bench":
        bench(sys.argv[2:] or list(SHAPES))
    elif mode == "tune":
        tune(sys.argv[2], sys.argv[3], sys.argv[4], [int(m) for m in sys.argv[5:]] or MS)
    elif mode == "tune_a16":
        tune_a16(sys.argv[2], sys.argv[3], sys.argv[4], [int(m) for m in sys.argv[5:]] or (1, 16))
