# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 with Macro Block Scaling (MBS, arXiv:2603.08713).

Format of a tensor with rows R and reduction dim K:
  * q: fp4 e2m1 codes, two per byte (low nibble = even k), uint8 [R, K/2];
  * s: one E8M0 scale per 32 k, chosen with the aiter/Quark "even" rule,
       uint8 [R, K/32] (row-major);
  * m: one E0M8 factor per macro block of MB k, stored as its 8 mantissa
       bits, f = 1 + m/256 in [1, 2), uint8 [R, K/MB].
A macro block is multiplied by f before plain MXFP4 quantization, so
    x ~= fp4(q) * 2^(s - 127) / f.
With m = 0 everywhere this is exactly aiter's MXFP4. MB = MBS_ROW (-1) makes
the whole row one macro block (one factor per row, m uint8 [R, 1]); a GEMM
then applies the factors in its epilogue only.

MBS-S picks m from the top 8 mantissa bits of 6/amax(macro block). MBS-D
searches `ncand` candidates for the smallest squared error: spread
geometrically over one octave starting at the MBS-S factor ("octave"), evenly
over [1, 2) as f = 1 + j/ncand ("linear", the grid of the AMS paper), or all
256 values.

A GEMM over two MBS operands computes
    C[i, j] = sum_kb sigma_a[i, kb] * sigma_b[j, kb] * P_kb[i, j],  sigma = 1/f,
where P_kb is the scaled-MFMA (E8M0) partial sum over macro block kb. It keeps
one accumulator by multiplying it by ratio[kb] = f[kb] / f[kb - 1] of each side
on entering macro block kb, and by sigma of the last block in the epilogue.
"""

import functools

import torch

from vllm.triton_utils import tl, triton

MBS_MACRO_BLOCKS = (128, 256, 512, 1024)
MBS_ROW = -1  # macro block of a whole row
MBS_GRIDS = ("octave", "linear")
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# ----------------------------------------------------------------------------
# Reference (torch). Mirrors the kernel arithmetic so results compare exactly.
# ----------------------------------------------------------------------------


def _fp4_code_ref(a: torch.Tensor) -> torch.Tensor:
    """|value| (fp32, divided by the E8M0 scale) -> e2m1 code 0..7: round to
    nearest, ties to even code, saturate at 6."""
    return (
        (a > 0.25).int()
        + (a >= 0.75).int()
        + (a > 1.25).int()
        + (a >= 1.75).int()
        + (a > 2.5).int()
        + (a >= 3.5).int()
        + (a > 5.0).int()
    )


def _e8m0_even_ref(amax: torch.Tensor) -> torch.Tensor:
    """Unbiased E8M0 exponent of amax (fp32 >= 0), aiter's `even` rule."""
    r = (amax.view(torch.int32) + 0x200000) & 0x7F800000
    return (((r >> 23) & 0xFF) - 129).clamp(-127, 127)


def _octave_candidates(ncand: int, device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [2.0 ** (-j / ncand) for j in range(ncand)], dtype=torch.float32, device=device
    )


def _mx_qdq_ref(xs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MXFP4 quant-dequant of xs [..., n*32] (fp32): (codes, exponents, deq)."""
    shp = xs.shape
    xb = xs.reshape(*shp[:-1], shp[-1] // 32, 32)
    e = _e8m0_even_ref(xb.abs().amax(-1))
    inv = ((127 - e) << 23).view(torch.float32)
    qx = xb * inv[..., None]
    code = _fp4_code_ref(qx.abs())
    val = torch.tensor(FP4_VALUES, device=xs.device)[code.long()]
    scale = ((e + 127).clamp(min=0) << 23).view(torch.float32)
    deq = torch.where(qx < 0, -val, val) * scale[..., None]
    sign = (qx.view(torch.int32) >> 31) & 1
    return (code | (sign << 3)).reshape(shp), e, deq.reshape(shp)


def mbs_candidates_ref(
    m0: torch.Tensor, ncand: int, grid: str = "octave"
) -> list[torch.Tensor]:
    """The `ncand` candidate mantissas (int32, shaped like m0) MBS-D tries."""
    if ncand == 256:
        return [torch.full_like(m0, j) for j in range(256)]
    if grid == "linear":
        assert 256 % ncand == 0, ncand
        return [torch.full_like(m0, j * (256 // ncand)) for j in range(ncand)]
    assert grid == "octave", grid
    f0 = 1.0 + m0.float() / 256.0
    cands = []
    for c in _octave_candidates(ncand, m0.device).tolist():
        f = f0 * torch.tensor(c, dtype=torch.float32, device=m0.device)
        f = torch.where(f < 1.0, f * 2.0, f)
        cands.append(((f - 1.0) * 256.0).int())
    return cands


def mbs_factor_ref(
    x: torch.Tensor, mb: int = 128, ncand: int = 1, grid: str = "octave"
) -> torch.Tensor:
    """E0M8 mantissas m [R, K/mb] (int32) that MBS picks for x [R, K]."""
    R, K = x.shape
    mb = K if mb == MBS_ROW else mb
    xm = x.float().reshape(R, K // mb, mb)
    amax = xm.abs().amax(-1)
    m0 = ((6.0 / amax).view(torch.int32) & 0x7F8000) >> 15
    if ncand == 1:
        return m0
    best_m, best_err = None, None
    for mj in mbs_candidates_ref(m0, ncand, grid):
        f = 1.0 + mj.float() / 256.0
        _, _, deq = _mx_qdq_ref(xm * f[..., None])
        err = (deq / f[..., None] - xm).pow(2).sum(-1)
        if best_m is None:
            best_m, best_err = mj, err
        else:
            better = err < best_err
            best_m = torch.where(better, mj, best_m)
            best_err = torch.where(better, err, best_err)
    return best_m


def mbs_quant_ref(
    x: torch.Tensor,
    mb: int = 128,
    ncand: int = 1,
    use_mbs: bool = True,
    grid: str = "octave",
    factors: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference quantizer: (q uint8 [R, K/2], s uint8 [R, K/32], m uint8 [R, K/mb]).

    `factors` (mantissas [R, K/mb]) skips the factor choice."""
    R, K = x.shape
    mb = K if mb == MBS_ROW else mb
    if factors is not None:
        m = factors.to(torch.int32).reshape(R, K // mb)
    elif use_mbs:
        m = mbs_factor_ref(x, mb, ncand, grid)
    else:
        m = torch.zeros(R, K // mb, dtype=torch.int32, device=x.device)
    f = (1.0 + m.float() / 256.0).repeat_interleave(mb, dim=1)
    code, e, _ = _mx_qdq_ref(x.float() * f)
    q = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    return q, (e + 127).to(torch.uint8), m.to(torch.uint8)


def mbs_dequant(
    q: torch.Tensor, s: torch.Tensor, m: torch.Tensor | None, mb: int = 128
) -> torch.Tensor:
    """(q, s, m) -> fp32 [..., K]; s and m row-major, m None for plain MXFP4."""
    q = q.view(torch.uint8)
    if mb == MBS_ROW:
        mb = 2 * q.shape[-1]
    codes = torch.stack([q & 0xF, q >> 4], dim=-1).reshape(*q.shape[:-1], -1).long()
    lut = torch.tensor(FP4_VALUES + tuple(-v for v in FP4_VALUES), device=q.device)
    val = lut[codes]
    scale = torch.exp2(s.view(torch.uint8).float() - 127.0).repeat_interleave(32, -1)
    out = val * scale
    if m is not None:
        out = out / (1.0 + m.view(torch.uint8).float() / 256.0).repeat_interleave(
            mb, -1
        )
    return out


# ----------------------------------------------------------------------------
# Quantization kernel
# ----------------------------------------------------------------------------


@triton.jit
def _fp4_code(a):
    """|value| (fp32, divided by the E8M0 scale) -> e2m1 code (int32 0..7):
    round to nearest, ties to even code, saturate at 6."""
    c = (a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32)
    c += (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
    c += (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32)
    c += (a > 5.0).to(tl.int32)
    return c


@triton.jit
def _fp4_value(c):
    """e2m1 magnitude code 0..7 -> fp32 value."""
    normal = ((((c >> 1) + 126) << 23) | ((c & 1) << 22)).to(tl.float32, bitcast=True)
    return tl.where(c < 2, c.to(tl.float32) * 0.5, normal)


@triton.jit
def _e8m0_even(amax):
    """Unbiased E8M0 exponent (int32) of amax (fp32 >= 0), aiter's `even` rule."""
    r = (amax.to(tl.int32, bitcast=True) + 0x200000) & 0x7F800000
    return tl.minimum(tl.maximum(((r >> 23) & 0xFF) - 129, -127), 127)


@triton.jit
def _block_amax(x3):
    """Per-row absolute maximum of x3 [BLOCK_M, MB/32, 32]."""
    return tl.max(tl.max(tl.abs(x3), axis=2), axis=1)


@triton.jit
def _block_sse(x3, f):
    """Squared error of MXFP4(x * f) / f against x, per row. x3 [BLOCK_M, MB/32, 32]."""
    xs = x3 * f[:, None, None]
    e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale = (tl.maximum(e + 127, 0) << 23).to(tl.float32, bitcast=True)
    qx = xs * inv[:, :, None]
    val = _fp4_value(_fp4_code(tl.abs(qx))) * scale[:, :, None]
    deq = tl.where(qx < 0, -val, val)
    deq = tl.math.div_rn(deq, f[:, None, None])
    d = deq - x3
    return tl.sum(tl.sum(d * d, axis=2), axis=1)


@triton.jit
def _static_m(amax, BLOCK_M: tl.constexpr):
    """MBS-S: top 8 mantissa bits of 6/amax (6/0 = inf has a zero mantissa)."""
    six = tl.full((BLOCK_M,), 6.0, tl.float32)
    return (tl.math.div_rn(six, amax).to(tl.int32, bitcast=True) & 0x7F8000) >> 15


@triton.jit
def _mbs_quant_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    m_ptr,
    cand_ptr,
    M,
    stride_xm,
    stride_qm,
    stride_sm,
    stride_mm,
    MB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NCAND: tl.constexpr,
    USE_MBS: tl.constexpr,
):
    """One program: BLOCK_M rows x one macro block of MB k.

    q and s are written through 32-bit views of the uint8 outputs. The block is
    viewed as [BLOCK_M, MB/32, 32] right after loading and every factor is
    applied in that view.
    """
    pid_m = tl.program_id(0)
    kb = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = offs_m < M
    offs_k = kb * MB + tl.arange(0, MB)
    xs = (
        tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
        .to(tl.float32)
        .reshape(BLOCK_M, MB // 32, 32)
    )

    if USE_MBS:
        m0 = _static_m(_block_amax(xs), BLOCK_M)
        if NCAND == 1:
            mval = m0
        else:
            f0 = 1.0 + m0.to(tl.float32) * (1.0 / 256.0)
            best_m = m0
            best_err = tl.full((BLOCK_M,), float("inf"), tl.float32)
            for j in range(NCAND):
                if NCAND == 256:
                    mj = tl.full((BLOCK_M,), 0, tl.int32) + j
                else:
                    fj = f0 * tl.load(cand_ptr + j)
                    fj = tl.where(fj < 1.0, fj * 2.0, fj)
                    mj = ((fj - 1.0) * 256.0).to(tl.int32)
                err = _block_sse(xs, 1.0 + mj.to(tl.float32) * (1.0 / 256.0))
                better = err < best_err
                best_err = tl.where(better, err, best_err)
                best_m = tl.where(better, mj, best_m)
            mval = best_m
        f = 1.0 + mval.to(tl.float32) * (1.0 / 256.0)
        xs = xs * f[:, None, None]
        tl.store(
            m_ptr + offs_m.to(tl.int64) * stride_mm + kb,
            mval.to(tl.uint8),
            mask=row_ok,
        )

    e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    qx = xs * inv[:, :, None]
    code = _fp4_code(tl.abs(qx)) | (((qx.to(tl.int32, bitcast=True) >> 31) & 1) << 3)
    # Codes and scales leave as 32-bit words (8 codes / 4 scales, little endian,
    # code 2b in the low nibble of byte b): storing the bytes themselves from an
    # fp32 input gave run-to-run different codes on gfx950 (Triton 3.7).
    q_words = tl.sum(
        code.reshape(BLOCK_M, MB // 8, 8).to(tl.uint32)
        << (tl.arange(0, 8) * 4).to(tl.uint32)[None, None, :],
        axis=2,
    )
    offs_qw = kb * (MB // 8) + tl.arange(0, MB // 8)
    tl.store(
        q_ptr + offs_m[:, None].to(tl.int64) * stride_qm + offs_qw[None, :],
        q_words.to(tl.int32, bitcast=True),
        mask=row_ok[:, None],
    )
    s_words = tl.sum(
        (e + 127).reshape(BLOCK_M, MB // 128, 4).to(tl.uint32)
        << (tl.arange(0, 4) * 8).to(tl.uint32)[None, None, :],
        axis=2,
    )
    offs_sw = kb * (MB // 128) + tl.arange(0, MB // 128)
    tl.store(
        s_ptr + offs_m[:, None].to(tl.int64) * stride_sm + offs_sw[None, :],
        s_words.to(tl.int32, bitcast=True),
        mask=row_ok[:, None],
    )


@triton.jit
def _mbs_quant_row_1pass_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    m_ptr,
    M,
    K,
    stride_xm,
    stride_qm,
    stride_sm,
    KP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_MBS: tl.constexpr,
    RECIP_OUT: tl.constexpr,
    USE_CVT: tl.constexpr,
):
    """One program: BLOCK_M whole rows (K <= KP, a power of two), read once.
    Same arithmetic as _mbs_quant_row_kernel with NCAND = 1 (the static factor
    of the row's absolute maximum)."""
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = offs_m < M
    offs_k = tl.arange(0, KP)
    x = tl.load(
        x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
        mask=row_ok[:, None] & (offs_k < K)[None, :],
        other=0.0,
    ).to(tl.float32)
    _quant_store_rows(
        x,
        offs_m,
        row_ok,
        q_ptr,
        s_ptr,
        m_ptr,
        K,
        stride_qm,
        stride_sm,
        KP,
        BLOCK_M,
        USE_MBS,
        RECIP_OUT,
        USE_CVT,
    )


@triton.jit
def _mbs_quant_row_silu_kernel(
    g_ptr,
    q_ptr,
    s_ptr,
    m_ptr,
    M,
    inter,
    stride_gm,
    stride_qm,
    stride_sm,
    IP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_MBS: tl.constexpr,
    USE_CVT: tl.constexpr,
):
    """_mbs_quant_row_1pass_kernel of h = silu(gate) * up for g = [gate | up]
    [M, 2 inter], rounded to g's dtype twice as vLLM's act_and_mul rounds it."""
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = offs_m < M
    offs_k = tl.arange(0, IP)
    mask = row_ok[:, None] & (offs_k < inter)[None, :]
    rows = g_ptr + offs_m[:, None].to(tl.int64) * stride_gm + offs_k[None, :]
    gate = tl.load(rows, mask=mask, other=0.0)
    up = tl.load(rows + inter, mask=mask, other=0.0)
    gf = gate.to(tl.float32)
    silu = (gf / (1.0 + tl.exp(-gf))).to(gate.dtype)
    h = (silu.to(tl.float32) * up.to(tl.float32)).to(gate.dtype).to(tl.float32)
    _quant_store_rows(
        h,
        offs_m,
        row_ok,
        q_ptr,
        s_ptr,
        m_ptr,
        inter,
        stride_qm,
        stride_sm,
        IP,
        BLOCK_M,
        USE_MBS,
        False,
        USE_CVT,
    )


@triton.jit
def _fp4_words(qx, BLOCK_M: tl.constexpr, KW: tl.constexpr, USE_CVT: tl.constexpr):
    """e2m1 codes of qx [BLOCK_M, KW] (divided by its E8M0 scales) as 32-bit
    words [BLOCK_M, KW/8]: 8 codes each, little endian, code 2b in the low
    nibble of byte b."""
    if USE_CVT:
        b = _fp4_pack(qx, BLOCK_M, KW, True)
        words = tl.sum(
            b.reshape(BLOCK_M, KW // 8, 4).to(tl.uint32)
            << (tl.arange(0, 4) * 8).to(tl.uint32)[None, None, :],
            axis=2,
        )
    else:
        code = _fp4_code(tl.abs(qx)) | (
            ((qx.to(tl.int32, bitcast=True) >> 31) & 1) << 3
        )
        words = tl.sum(
            code.reshape(BLOCK_M, KW // 8, 8).to(tl.uint32)
            << (tl.arange(0, 8) * 4).to(tl.uint32)[None, None, :],
            axis=2,
        )
    return words


@triton.jit
def _quant_store_rows(
    x,
    offs_m,
    row_ok,
    q_ptr,
    s_ptr,
    m_ptr,
    K,
    stride_qm,
    stride_sm,
    KP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_MBS: tl.constexpr,
    RECIP_OUT: tl.constexpr,
    USE_CVT: tl.constexpr,
):
    """Per-row MBS-S (or plain, USE_MBS off) MXFP4 of whole rows x [BLOCK_M, KP]
    (zero beyond K), stored as in _mbs_quant_kernel. RECIP_OUT stores each row's
    1/f (fp32) instead of its mantissa, what the dense GEMM epilogue reads."""
    xs = x.reshape(BLOCK_M, KP // 32, 32)
    if USE_MBS:
        mval = _static_m(_block_amax(xs), BLOCK_M)
        f = 1.0 + mval.to(tl.float32) * (1.0 / 256.0)
        if RECIP_OUT:
            r = tl.math.div_rn(tl.full((), 1.0, tl.float32), f)
            tl.store(m_ptr + offs_m, r, mask=row_ok)
        else:
            tl.store(m_ptr + offs_m, mval.to(tl.uint8), mask=row_ok)
        xs = xs * f[:, None, None]
    e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    qx = (xs * inv[:, :, None]).reshape(BLOCK_M, KP)
    q_words = _fp4_words(qx, BLOCK_M, KP, USE_CVT)
    offs_qw = tl.arange(0, KP // 8)
    tl.store(
        q_ptr + offs_m[:, None].to(tl.int64) * stride_qm + offs_qw[None, :],
        q_words.to(tl.int32, bitcast=True),
        mask=row_ok[:, None] & (offs_qw < K // 8)[None, :],
    )
    s_words = tl.sum(
        (e + 127).reshape(BLOCK_M, KP // 128, 4).to(tl.uint32)
        << (tl.arange(0, 4) * 8).to(tl.uint32)[None, None, :],
        axis=2,
    )
    offs_sw = tl.arange(0, KP // 128)
    tl.store(
        s_ptr + offs_m[:, None].to(tl.int64) * stride_sm + offs_sw[None, :],
        s_words.to(tl.int32, bitcast=True),
        mask=row_ok[:, None] & (offs_sw < K // 128)[None, :],
    )


@triton.jit
def _mbs_quant_row_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    m_ptr,
    cand_ptr,
    M,
    K,
    stride_xm,
    stride_qm,
    stride_sm,
    chunks_per_prog,
    CHUNK: tl.constexpr,
    AMAX_CHUNK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NCAND: tl.constexpr,
    LINEAR: tl.constexpr,
    USE_MBS: tl.constexpr,
    FIXED_M: tl.constexpr,
    RECIP_OUT: tl.constexpr,
    USE_CVT: tl.constexpr,
):
    """One program: BLOCK_M rows x `chunks_per_prog` chunks of CHUNK k, one
    factor per row (the whole row is the macro block).

    Every program of a row block derives the row's factor from the whole row
    (L2 hits after the first), AMAX_CHUNK k per load, and converts only its own
    chunks, so a few rows still spread over many programs. FIXED_M reads the
    factors from m instead. q and s leave as 32-bit words, as in
    _mbs_quant_kernel.
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = offs_m < M
    x_rows = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    n_chunks = K // CHUNK

    if USE_MBS:
        if FIXED_M:
            mval = tl.load(m_ptr + offs_m, mask=row_ok, other=0).to(tl.int32)
        else:
            amax = tl.zeros((BLOCK_M,), tl.float32)
            for k0 in range(0, K, AMAX_CHUNK):
                offs_k = k0 + tl.arange(0, AMAX_CHUNK)
                xc = tl.load(
                    x_rows + offs_k[None, :],
                    mask=row_ok[:, None] & (offs_k < K)[None, :],
                    other=0.0,
                ).to(tl.float32)
                amax = tl.maximum(amax, tl.max(tl.abs(xc), axis=1))
            m0 = _static_m(amax, BLOCK_M)
            if NCAND == 1:
                mval = m0
            else:
                f0 = 1.0 + m0.to(tl.float32) * (1.0 / 256.0)
                best_m = m0
                best_err = tl.full((BLOCK_M,), float("inf"), tl.float32)
                for j in range(NCAND):
                    if NCAND == 256:
                        mj = tl.full((BLOCK_M,), 0, tl.int32) + j
                    elif LINEAR:
                        mj = tl.full((BLOCK_M,), 0, tl.int32) + j * (256 // NCAND)
                    else:
                        fj = f0 * tl.load(cand_ptr + j)
                        fj = tl.where(fj < 1.0, fj * 2.0, fj)
                        mj = ((fj - 1.0) * 256.0).to(tl.int32)
                    fj = 1.0 + mj.to(tl.float32) * (1.0 / 256.0)
                    err = tl.zeros((BLOCK_M,), tl.float32)
                    for c in range(n_chunks):
                        x3 = (
                            tl.load(
                                x_rows + c * CHUNK + tl.arange(0, CHUNK)[None, :],
                                mask=row_ok[:, None],
                                other=0.0,
                            )
                            .to(tl.float32)
                            .reshape(BLOCK_M, CHUNK // 32, 32)
                        )
                        err += _block_sse(x3, fj)
                    better = err < best_err
                    best_err = tl.where(better, err, best_err)
                    best_m = tl.where(better, mj, best_m)
                mval = best_m
            if pid_k == 0:
                if RECIP_OUT:
                    f_out = 1.0 + mval.to(tl.float32) * (1.0 / 256.0)
                    r = tl.math.div_rn(tl.full((), 1.0, tl.float32), f_out)
                    tl.store(m_ptr + offs_m, r, mask=row_ok)
                else:
                    tl.store(m_ptr + offs_m, mval.to(tl.uint8), mask=row_ok)
        f = 1.0 + mval.to(tl.float32) * (1.0 / 256.0)

    c0 = pid_k * chunks_per_prog
    for c in range(c0, tl.minimum(c0 + chunks_per_prog, n_chunks)):
        xs = (
            tl.load(
                x_rows + c * CHUNK + tl.arange(0, CHUNK)[None, :],
                mask=row_ok[:, None],
                other=0.0,
            )
            .to(tl.float32)
            .reshape(BLOCK_M, CHUNK // 32, 32)
        )
        if USE_MBS:
            xs = xs * f[:, None, None]
        e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
        inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
        qx = (xs * inv[:, :, None]).reshape(BLOCK_M, CHUNK)
        q_words = _fp4_words(qx, BLOCK_M, CHUNK, USE_CVT)
        offs_qw = c * (CHUNK // 8) + tl.arange(0, CHUNK // 8)
        tl.store(
            q_ptr + offs_m[:, None].to(tl.int64) * stride_qm + offs_qw[None, :],
            q_words.to(tl.int32, bitcast=True),
            mask=row_ok[:, None],
        )
        s_words = tl.sum(
            (e + 127).reshape(BLOCK_M, CHUNK // 128, 4).to(tl.uint32)
            << (tl.arange(0, 4) * 8).to(tl.uint32)[None, None, :],
            axis=2,
        )
        offs_sw = c * (CHUNK // 128) + tl.arange(0, CHUNK // 128)
        tl.store(
            s_ptr + offs_m[:, None].to(tl.int64) * stride_sm + offs_sw[None, :],
            s_words.to(tl.int32, bitcast=True),
            mask=row_ok[:, None],
        )


@functools.cache
def _candidates(ncand: int, device: torch.device) -> torch.Tensor:
    return _octave_candidates(max(ncand, 1), device)


def mbs_quantize(
    x: torch.Tensor,
    mb: int = 128,
    ncand: int = 16,
    use_mbs: bool = True,
    grid: str = "octave",
    factors: torch.Tensor | None = None,
    recip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize x [M, K] (bf16/fp16/fp32) to MXFP4 (+ MBS factors).

    Returns (q uint8 [M, K/2], s uint8 [M, K/32], m uint8 [M, K/mb] or None;
    [M, 1] for mb = MBS_ROW). `ncand` > 1 searches that many factors per macro
    block (MBS-D) on `grid`; 1 takes the static factor (MBS-S), as activations
    do. `factors` (per-row mantissas [M] or [M, 1], mb = MBS_ROW) are used as
    given. `recip` (static per-row factors) returns 1/f as fp32 [M, 1] in place
    of the mantissas, what the dense GEMM reads."""
    assert x.dim() == 2 and x.stride(1) == 1, "expects a row-major 2D tensor"
    assert grid in MBS_GRIDS, grid
    if mb == MBS_ROW:
        return _mbs_quantize_row(x, ncand, use_mbs, grid, factors, recip)
    assert factors is None, "given factors are supported per row only"
    assert not recip, "reciprocal factors are supported per row only"
    M, K = x.shape
    assert mb in MBS_MACRO_BLOCKS and K % mb == 0, (K, mb)
    assert grid == "octave" or ncand in (1, 256), "linear grid: per row only"
    ncand = ncand if use_mbs else 1
    dev = x.device
    q = torch.empty(M, K // 2, dtype=torch.uint8, device=dev)
    s = torch.empty(M, K // 32, dtype=torch.uint8, device=dev)
    m = torch.empty(M, K // mb, dtype=torch.uint8, device=dev) if use_mbs else None
    if M == 0:
        return q, s, m
    if ncand > 1:
        block_m = 8
    else:
        # small M: no masked rows, and enough programs to fill the GPU
        block_m = min(32, triton.next_power_of_2(M))
        while block_m > 8 and triton.cdiv(M, block_m) * (K // mb) < 512:
            block_m //= 2
    num_warps = (
        4 if ncand > 1 or block_m * mb >= 4096 else (2 if block_m * mb >= 1024 else 1)
    )
    grid = (triton.cdiv(M, block_m), K // mb)
    q_words, s_words = q.view(torch.int32), s.view(torch.int32)
    _mbs_quant_kernel[grid](
        x,
        q_words,
        s_words,
        m if m is not None else q,
        _candidates(ncand, dev),
        M,
        x.stride(0),
        q_words.stride(0),
        s_words.stride(0),
        m.stride(0) if m is not None else 0,
        MB=mb,
        BLOCK_M=block_m,
        NCAND=ncand,
        USE_MBS=use_mbs,
        num_warps=num_warps,
    )
    return q, s, m


_ROW_1PASS_MAX_K = 16384  # values per program the single-pass quantizer holds


def _row_1pass_tiling(
    M: int, kp: int, block_m: int | None = None, num_warps: int | None = None
) -> tuple[int, int]:
    if block_m is None:
        block_m = max(1, _ROW_1PASS_MAX_K // kp)
        while block_m > 1 and triton.cdiv(M, block_m) < 512:
            block_m //= 2
    if num_warps is None:
        num_warps = 8 if block_m * kp >= 8192 else 4
    return block_m, num_warps


def mbs_quantize_silu_mul(
    g: torch.Tensor, use_mbs: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """mbs_quantize(silu(gate) * up, MBS_ROW, 1, use_mbs) for g = [gate | up]
    [M, 2I] (vLLM's act_and_mul rounding), without writing the product out."""
    assert g.dim() == 2 and g.stride(1) == 1
    M, two_i = g.shape
    inter = two_i // 2
    ip = triton.next_power_of_2(inter)
    assert inter % 128 == 0 and ip <= _ROW_1PASS_MAX_K, inter
    q = torch.empty(M, inter // 2, dtype=torch.uint8, device=g.device)
    s = torch.empty(M, inter // 32, dtype=torch.uint8, device=g.device)
    m = torch.empty(M, 1, dtype=torch.uint8, device=g.device) if use_mbs else None
    if M == 0:
        return q, s, m
    block_m, num_warps = _row_1pass_tiling(M, ip)
    q_words, s_words = q.view(torch.int32), s.view(torch.int32)
    _mbs_quant_row_silu_kernel[(triton.cdiv(M, block_m),)](
        g,
        q_words,
        s_words,
        m if m is not None else q,
        M,
        inter,
        g.stride(0),
        q_words.stride(0),
        s_words.stride(0),
        IP=ip,
        BLOCK_M=block_m,
        USE_MBS=use_mbs,
        USE_CVT=_has_fp4_cvt(),
        num_warps=num_warps,
    )
    return q, s, m


def _mbs_quantize_row_1pass(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    m: torch.Tensor | None,
    block_m: int | None = None,
    num_warps: int | None = None,
) -> None:
    """Static-factor (or plain) per-row quantization, each row read once; m
    receives 1/f when it is fp32."""
    M, K = x.shape
    kp = triton.next_power_of_2(K)
    block_m, num_warps = _row_1pass_tiling(M, kp, block_m, num_warps)
    q_words, s_words = q.view(torch.int32), s.view(torch.int32)
    _mbs_quant_row_1pass_kernel[(triton.cdiv(M, block_m),)](
        x,
        q_words,
        s_words,
        m if m is not None else q,
        M,
        K,
        x.stride(0),
        q_words.stride(0),
        s_words.stride(0),
        KP=kp,
        BLOCK_M=block_m,
        USE_MBS=m is not None,
        RECIP_OUT=m is not None and m.dtype == torch.float32,
        USE_CVT=_has_fp4_cvt(),
        num_warps=num_warps,
    )


def _mbs_quantize_row(
    x: torch.Tensor,
    ncand: int,
    use_mbs: bool,
    grid: str,
    factors: torch.Tensor | None,
    recip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """mbs_quantize with one factor per row (the row is the macro block)."""
    M, K = x.shape
    assert K % 128 == 0, f"per-row MBS needs K % 128 == 0, got {K}"
    dev = x.device
    chunk = 256 if K % 256 == 0 else 128
    q = torch.empty(M, K // 2, dtype=torch.uint8, device=dev)
    s = torch.empty(M, K // 32, dtype=torch.uint8, device=dev)
    fixed = use_mbs and factors is not None
    recip = recip and use_mbs
    assert not (recip and (fixed or ncand > 1)), "1/f is returned for static factors"
    if not use_mbs:
        m = None
    elif fixed:
        assert factors is not None and factors.numel() == M, (factors.shape, M)
        m = factors.view(torch.uint8).reshape(M, 1).contiguous()
    else:
        m = torch.empty(M, 1, dtype=torch.float32 if recip else torch.uint8, device=dev)
    if M == 0:
        return q, s, m
    ncand = ncand if use_mbs and not fixed else 1
    kp = triton.next_power_of_2(K)
    # a few long rows: the split two-pass kernel spreads each row over programs
    if ncand == 1 and not fixed and kp <= _ROW_1PASS_MAX_K and (kp <= 8192 or M > 64):
        _mbs_quantize_row_1pass(x, q, s, m)
        return q, s, m
    n_chunks = K // chunk
    if ncand > 1:
        block_m, chunks_per_prog = 8, n_chunks
    else:
        # Few rows: split each row over programs that all read it for the
        # factor, to fill the GPU.
        block_m = min(32, triton.next_power_of_2(M))
        while block_m > 2 and triton.cdiv(M, block_m) < 256:
            block_m //= 2
        split = min(n_chunks, max(1, triton.cdiv(512, triton.cdiv(M, block_m))))
        chunks_per_prog = triton.cdiv(n_chunks, split)
    # The maximum pass reads up to 16K values per load (the whole row for few rows).
    amax_chunk = min(triton.next_power_of_2(K), max(chunk, 16384 // block_m))
    num_warps = 4 if ncand > 1 or block_m * amax_chunk >= 4096 else 2
    grid_ = (triton.cdiv(M, block_m), triton.cdiv(n_chunks, chunks_per_prog))
    q_words, s_words = q.view(torch.int32), s.view(torch.int32)
    _mbs_quant_row_kernel[grid_](
        x,
        q_words,
        s_words,
        m if m is not None else q,
        _candidates(ncand, dev),
        M,
        K,
        x.stride(0),
        q_words.stride(0),
        s_words.stride(0),
        chunks_per_prog,
        CHUNK=chunk,
        AMAX_CHUNK=amax_chunk,
        BLOCK_M=block_m,
        NCAND=ncand,
        LINEAR=grid == "linear",
        USE_MBS=use_mbs,
        FIXED_M=fixed,
        RECIP_OUT=recip,
        USE_CVT=_has_fp4_cvt(),
        num_warps=num_warps,
    )
    return q, s, m


# ----------------------------------------------------------------------------
# Per-row MBS dense GEMM (linear layers)
# ----------------------------------------------------------------------------


@triton.jit
def _mbs_row_epilogue(
    offs_m,
    offs_n,
    M,
    N,
    am_ptr,
    wm_ptr,
    bias_ptr,
    ACT_F,
    W_F,
    HAS_BIAS,
    A_RECIP,
    W_RECIP,
):
    """(1/f_a[m], 1/f_w[n], bias[n]) for _mbs_row_apply, f = 1 + mantissa/256
    (the factor arithmetic of the MBS MoE epilogue); disabled terms are 1 / 0.
    A_RECIP / W_RECIP: that side is given as fp32 1/f (mbs_recip) instead of
    uint8 mantissas, which spares the divisions. GEMMs load them before the
    main loop, which hides the latency."""
    one = tl.full((), 1.0, tl.float32)
    r_a = tl.zeros_like(offs_m).to(tl.float32) + 1.0
    r_w = tl.zeros_like(offs_n).to(tl.float32) + 1.0
    bias = tl.zeros_like(offs_n).to(tl.float32)
    a_ptrs = am_ptr + tl.where(offs_m < M, offs_m, 0)
    w_ptrs = wm_ptr + tl.where(offs_n < N, offs_n, 0)
    if ACT_F:
        r_a = tl.load(a_ptrs) if A_RECIP else tl.math.div_rn(one, _mbs_factor(a_ptrs))
    if W_F:
        r_w = tl.load(w_ptrs) if W_RECIP else tl.math.div_rn(one, _mbs_factor(w_ptrs))
    if HAS_BIAS:
        bias = tl.load(bias_ptr + tl.where(offs_n < N, offs_n, 0)).to(tl.float32)
    return r_a, r_w, bias


@triton.jit
def _mbs_row_apply(acc, r_a, r_w, bias, ACT_F, W_F, HAS_BIAS):
    """Divide acc by f_a[m] and f_w[n] (and add bias[n]) from _mbs_row_epilogue."""
    if ACT_F:
        acc = acc * r_a[:, None]
    if W_F:
        acc = acc * r_w[None, :]
    if HAS_BIAS:
        acc = acc + bias[None, :]
    return acc


@triton.jit
def _mbs_factor(m_ptrs):
    return 1.0 + tl.load(m_ptrs).to(tl.float32) * (1.0 / 256.0)


@triton.jit
def _xcd_remap(pid, num_pids, NUM_XCDS: tl.constexpr):
    """Give each of the NUM_XCDS XCDs (which take launch pids round-robin) a
    contiguous range of tile ids."""
    per_xcd = (num_pids + NUM_XCDS - 1) // NUM_XCDS
    tall = num_pids % NUM_XCDS
    if tall == 0:
        tall = tl.cast(NUM_XCDS, tall.type)
    xcd = pid % NUM_XCDS
    local = pid // NUM_XCDS
    if xcd < tall:
        pid = xcd * per_xcd + local
    else:
        pid = tall * per_xcd + (xcd - tall) * (per_xcd - 1) + local
    return pid


@triton.jit
def _grouped_tile(pid, num_pid_m, num_pid_n, GROUP_SIZE_M: tl.constexpr):
    """(pid_m, pid_n) with GROUP_SIZE_M row tiles walked together (L2 reuse)."""
    if GROUP_SIZE_M == 1:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        group = GROUP_SIZE_M * num_pid_n
        first_m = (pid // group) * GROUP_SIZE_M
        size_m = min(num_pid_m - first_m, GROUP_SIZE_M)
        pid_m = first_m + pid % size_m
        pid_n = (pid % group) // size_m
    return pid_m, pid_n


@triton.jit
def _mbs_row_gemm_kernel(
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
    A_RECIP: tl.constexpr,
    W_RECIP: tl.constexpr,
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
            r_a, r_w, bias = _mbs_row_epilogue(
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
                A_RECIP,
                W_RECIP,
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


@triton.jit
def _mbs_row_splitk_reduce_kernel(
    p_ptr,
    c_ptr,
    am_ptr,
    wm_ptr,
    bias_ptr,
    M,
    N,
    stride_pk,
    stride_pm,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KSPLIT: tl.constexpr,
    MAX_KSPLIT: tl.constexpr,
    ACT_F: tl.constexpr,
    W_F: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    A_RECIP: tl.constexpr,
    W_RECIP: tl.constexpr,
):
    """Sum the split-K partials of _mbs_row_gemm_kernel, then the factors and bias."""
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, MAX_KSPLIT)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    r_a, r_w, bias = _mbs_row_epilogue(
        offs_m,
        offs_n,
        M,
        N,
        am_ptr,
        wm_ptr,
        bias_ptr,
        ACT_F,
        W_F,
        HAS_BIAS,
        A_RECIP,
        W_RECIP,
    )
    p = tl.load(
        p_ptr
        + offs_k[:, None, None] * stride_pk
        + offs_m[None, :, None].to(tl.int64) * stride_pm
        + offs_n[None, None, :],
        mask=(offs_k[:, None, None] < KSPLIT) & mask[None, :, :],
        other=0.0,
    )
    acc = _mbs_row_apply(tl.sum(p, axis=0), r_a, r_w, bias, ACT_F, W_F, HAS_BIAS)
    tl.store(
        c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=mask,
    )


def _mbs_row_gemm_config(M: int, N: int, K: int) -> dict:
    """Tiling for M x N x 2K. Up to 256 rows: AITER's tuned MXFP4 GEMM config
    (split-K for few rows). Beyond, its 256x256 / 4-warp tiles spill registers
    on gfx950; 8-warp tiles of 128x128 (K step 512) and, from 2048 rows,
    256x128 (K step 256) were 1.1-5x faster on the Qwen3-8B linear shapes."""
    from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp4wfp4 import _get_config
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import get_splitk

    if M > 256:
        block_m, block_k = (128, 512) if M < 2048 else (256, 256)
        return {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": min(block_k, triton.next_power_of_2(2 * K)),
            "GROUP_SIZE_M": 4,
            "num_warps": 8,
            "num_stages": 2,
            "waves_per_eu": 1,
            "matrix_instr_nonkdim": 16,
            "cache_modifier": None,
            "NUM_KSPLIT": 1,
            "SPLITK_BLOCK_SIZE": 2 * K,
        }
    cfg = dict(_get_config(M, N, K)[0])
    if cfg["NUM_KSPLIT"] > 1:
        cfg["SPLITK_BLOCK_SIZE"], cfg["BLOCK_SIZE_K"], cfg["NUM_KSPLIT"] = get_splitk(
            K, cfg["BLOCK_SIZE_K"], cfg["NUM_KSPLIT"]
        )
    if cfg["BLOCK_SIZE_K"] >= 2 * K:
        cfg["BLOCK_SIZE_K"] = triton.next_power_of_2(2 * K)
        cfg["NUM_KSPLIT"] = 1
    cfg["BLOCK_SIZE_K"] = max(cfg["BLOCK_SIZE_K"], 128)
    if cfg["NUM_KSPLIT"] == 1:
        cfg["SPLITK_BLOCK_SIZE"] = 2 * K
    return cfg


def mbs_row_gemm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    xm: torch.Tensor | None,
    wq: torch.Tensor,
    ws: torch.Tensor,
    wm: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    config: dict | None = None,
) -> torch.Tensor:
    """[M, N] = x W^T from per-row MBS operands (mbs_quantize(..., MBS_ROW) of x
    [M, K] and W [N, K]; None mantissas: plain MXFP4 on that side). The factors
    are constant along K, so the GEMM main loop is the plain MXFP4 one (AITER's
    tiling and tuned configs unless `config` is given) and the factors are
    divided out before the store. Either side's factors may be uint8 mantissas
    or fp32 reciprocals 1/f (mbs_quantize(..., recip=True), mbs_recip), the
    same result; the reciprocals spare the epilogue its divisions."""
    M, K = xq.shape
    N = wq.shape[0]
    out = torch.empty(M, N, dtype=out_dtype, device=xq.device)
    if M == 0:
        return out
    cfg = dict(config) if config is not None else _mbs_row_gemm_config(M, N, K)
    ksplit, splitk_block = cfg["NUM_KSPLIT"], cfg["SPLITK_BLOCK_SIZE"]
    block_k = cfg["BLOCK_SIZE_K"]
    even_k = K % (block_k // 2) == 0 and splitk_block % block_k == 0
    even_k = even_k and K % (splitk_block // 2) == 0
    c = (
        out
        if ksplit == 1
        else torch.empty(ksplit, M, N, dtype=torch.float32, device=xq.device)
    )
    flags = dict(
        ACT_F=xm is not None,
        W_F=wm is not None,
        HAS_BIAS=bias is not None,
        A_RECIP=xm is not None and xm.dtype == torch.float32,
        W_RECIP=wm is not None and wm.dtype == torch.float32,
    )
    am, wmv, b = (t if t is not None else xq for t in (xm, wm, bias))
    grid = (
        ksplit
        * triton.cdiv(M, cfg["BLOCK_SIZE_M"])
        * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),
    )
    _mbs_row_gemm_kernel[grid](
        xq,
        wq,
        c,
        xs,
        ws,
        am,
        wmv,
        b,
        M,
        N,
        K,
        xq.stride(0),
        wq.stride(0),
        0 if ksplit == 1 else c.stride(0),
        c.stride(-2),
        xs.stride(0),
        ws.stride(0),
        BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
        NUM_KSPLIT=ksplit,
        SPLITK_BLOCK_SIZE=splitk_block,
        EVEN_K=even_k,
        cache_modifier=cfg["cache_modifier"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
        waves_per_eu=cfg["waves_per_eu"],
        matrix_instr_nonkdim=cfg["matrix_instr_nonkdim"],
        **flags,
    )
    if ksplit > 1:
        block_m, block_n = 16, 64
        _mbs_row_splitk_reduce_kernel[
            (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
        ](
            c,
            out,
            am,
            wmv,
            b,
            M,
            N,
            c.stride(0),
            c.stride(1),
            out.stride(0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            KSPLIT=triton.cdiv(K, splitk_block // 2),
            MAX_KSPLIT=triton.next_power_of_2(ksplit),
            **flags,
        )
    return out


@functools.cache
def _has_fp4_cvt() -> bool:
    """gfx950 rounds a pair of fp32 values to packed e2m1 in one instruction."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


@functools.cache
def _recip_table(device: torch.device) -> torch.Tensor:
    # IEEE division on the host: the kernels' div_rn(1, f) for every mantissa
    m = torch.arange(256, dtype=torch.float32)
    return (1.0 / (1.0 + m * (1.0 / 256.0))).to(device)


def mbs_recip(m: torch.Tensor | None) -> torch.Tensor | None:
    """fp32 1/f [R] of per-row mantissas m (uint8 [R] or [R, 1], f = 1 + m/256),
    bit for bit what the GEMM epilogue would compute from m."""
    if m is None:
        return None
    return _recip_table(m.device)[m.reshape(-1).long()]


@triton.jit
def _fp4_pack(qx, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, USE_CVT: tl.constexpr):
    """Pack qx [BLOCK_M, BLOCK_K] (divided by its E8M0 scales) into e2m1 bytes
    [BLOCK_M, BLOCK_K/2], low nibble = even k, rounded as _fp4_code rounds."""
    lo, hi = tl.split(qx.reshape(BLOCK_M, BLOCK_K // 2, 2))
    if USE_CVT:
        packed = tl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3",
            "=v,v,v,v",
            args=[lo, hi, 1.0],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
    else:
        lo_c = _fp4_code(tl.abs(lo)) | (
            ((lo.to(tl.int32, bitcast=True) >> 31) & 1) << 3
        )
        hi_c = _fp4_code(tl.abs(hi)) | (
            ((hi.to(tl.int32, bitcast=True) >> 31) & 1) << 3
        )
        packed = lo_c | (hi_c << 4)
    return packed.to(tl.uint8)


@triton.jit
def _mbs_row_gemm_a16_kernel(
    x_ptr,
    b_ptr,
    c_ptr,
    bs_ptr,
    wm_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_bn,
    stride_cm,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    AMAX_CHUNK: tl.constexpr,
    EVEN_K: tl.constexpr,
    ACT_MBS: tl.constexpr,
    W_F: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    W_RECIP: tl.constexpr,
    USE_CVT: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    """mbs_row_linear of a few rows x [M, K] (16-bit) in one kernel: a program
    reads its rows once for their static factors, then quantizes each x tile to
    MXFP4 in registers (the arithmetic of _quant_store_rows) for the
    _mbs_row_gemm_kernel main loop, and divides the factors out before the store."""
    tl.assume(stride_xm > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_bsn > 0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = tl.program_id(0) // num_pid_n
    pid_n = tl.program_id(0) % num_pid_n
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    row_ok = offs_m < M
    r_a, r_w, bias = _mbs_row_epilogue(
        offs_m,
        offs_cn,
        M,
        N,
        wm_ptr,
        wm_ptr,
        bias_ptr,
        False,
        W_F,
        HAS_BIAS,
        False,
        W_RECIP,
    )
    x_rows = x_ptr + tl.where(row_ok, offs_m, 0)[:, None] * stride_xm
    if ACT_MBS:
        amax = tl.zeros((BLOCK_SIZE_M,), tl.float32)
        offs_c = tl.arange(0, AMAX_CHUNK)
        for k0 in range(0, K, AMAX_CHUNK):
            xa = tl.load(
                x_rows + (k0 + offs_c)[None, :],
                mask=row_ok[:, None] & ((k0 + offs_c) < K)[None, :],
                other=0.0,
            )
            amax = tl.maximum(amax, tl.max(tl.abs(xa), axis=1).to(tl.float32))
        f = 1.0 + _static_m(amax, BLOCK_SIZE_M).to(tl.float32) * (1.0 / 256.0)
        r_a = tl.math.div_rn(tl.full((), 1.0, tl.float32), f)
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
            # out-of-range scales must read as 2^0, not 0xFF (NaN in E8M0)
            k_left = K - k * BLOCK_SIZE_K
            a = tl.load(
                a_ptrs, mask=row_ok[:, None] & (offs_k[None, :] < k_left), other=0.0
            )
            b = tl.load(
                b_ptrs,
                mask=offs_kb[:, None] < k_left // 2,
                other=0,
                cache_modifier=cache_modifier,
            )
            b_s = tl.load(
                bs_ptrs,
                mask=offs_ks[None, :] < k_left // 32,
                other=127,
                cache_modifier=cache_modifier,
            )
        xs = a.to(tl.float32)
        if ACT_MBS:
            xs = xs * f[:, None]
        xs = xs.reshape(BLOCK_SIZE_M, BLOCK_SIZE_K // 32, 32)
        e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
        inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
        a_q = _fp4_pack(
            (xs * inv[:, :, None]).reshape(BLOCK_SIZE_M, BLOCK_SIZE_K),
            BLOCK_SIZE_M,
            BLOCK_SIZE_K,
            USE_CVT,
        )
        acc = tl.dot_scaled(a_q, (e + 127).to(tl.uint8), "e2m1", b, b_s, "e2m1", acc)
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K // 2
        bs_ptrs += BLOCK_SIZE_K // 32
    acc = _mbs_row_apply(acc, r_a, r_w, bias, ACT_MBS, W_F, HAS_BIAS)
    c_ptrs = c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_cn[None, :]
    c_mask = row_ok[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def _mbs_row_a16_config(M: int, N: int, K: int) -> dict | None:
    """Tiling of _mbs_row_gemm_a16_kernel for M x N x K, None where quantizing x
    in a kernel of its own is faster: every column tile quantizes all of x."""
    if M > 8 or M * K > 32768:
        return None
    block_n = 64 if N > 4096 else 16
    block_k = 1024 if triton.cdiv(N, block_n) <= 256 else 512
    return {
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": min(block_k, triton.next_power_of_2(K)),
        "num_warps": 4,
        "num_stages": 2,
        "waves_per_eu": 2,
        "cache_modifier": None,
    }


def mbs_row_linear_a16(
    x: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    wm: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    act_mbs: bool = True,
    config: dict | None = None,
) -> torch.Tensor:
    """mbs_row_linear in one kernel, x quantized inside the GEMM: the same result,
    faster for a few rows (each column tile quantizes all of x again)."""
    assert x.dim() == 2 and x.stride(1) == 1, "expects a row-major 2D tensor"
    M, K = x.shape
    N = wq.shape[0]
    assert K % 128 == 0, f"per-row MBS needs K % 128 == 0, got {K}"
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    cfg = dict(config) if config is not None else _mbs_row_a16_config(M, N, K)
    assert cfg is not None, (M, N, K)
    block_m = min(16, triton.next_power_of_2(M))
    block_k = cfg["BLOCK_SIZE_K"]
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),)
    _mbs_row_gemm_a16_kernel[grid](
        x,
        wq,
        out,
        ws,
        wm if wm is not None else wq,
        bias if bias is not None else wq,
        M,
        N,
        K,
        x.stride(0),
        wq.stride(0),
        out.stride(0),
        ws.stride(0),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=block_k,
        AMAX_CHUNK=min(triton.next_power_of_2(K), 16384 // block_m),
        EVEN_K=K % block_k == 0,
        ACT_MBS=act_mbs,
        W_F=wm is not None,
        HAS_BIAS=bias is not None,
        W_RECIP=wm is not None and wm.dtype == torch.float32,
        USE_CVT=_has_fp4_cvt(),
        cache_modifier=cfg["cache_modifier"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
        waves_per_eu=cfg["waves_per_eu"],
        matrix_instr_nonkdim=16,
    )
    return out


def mbs_row_linear(
    x: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    wm: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    act_mbs: bool = True,
    one_kernel: bool = True,
) -> torch.Tensor:
    """Per-row MBS W4A4 linear: x [M, K] is quantized per token (static factor
    when act_mbs, else plain MXFP4), W given as per-row MBS operands (`wm`
    mantissas or, faster, mbs_recip(mantissas)). A few rows take
    mbs_row_linear_a16 unless `one_kernel` is False."""
    M, K = x.shape
    config = _mbs_row_a16_config(M, wq.shape[0], K) if one_kernel else None
    if config is not None and x.stride(1) == 1:
        return mbs_row_linear_a16(x, wq, ws, wm, bias, act_mbs, config)
    xq, xs, xr = mbs_quantize(x, MBS_ROW, 1, act_mbs, recip=True)
    return mbs_row_gemm(xq, xs, xr, wq, ws, wm, bias, x.dtype)
