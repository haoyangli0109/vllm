# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-row MXFP4 macro block scaling (`mxfp4_mbs_row`) for linear layers."""

import pytest
import torch

from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.mxfp4_mbs import (
    Mxfp4MbsRowOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils import mxfp4_mbs_utils
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    FP4_VALUES,
    MBS_ROW,
    _fp4_pack,
    _has_fp4_cvt,
    _mbs_row_a16_config,
    mbs_dequant,
    mbs_quantize,
    mbs_recip,
    mbs_row_gemm,
    mbs_row_linear,
    mbs_row_linear_a16,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import aux_stream

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and current_platform.supports_mx()),
    reason="needs a ROCm GPU with MX formats (gfx950) for the MXFP4 GEMM",
)


def _operands(M: int, N: int, K: int, act_mbs: bool, weight_mbs: bool):
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    x[::3] *= 9.0
    w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
    w[::5] *= 7.0
    xq, xs, xm = mbs_quantize(x, MBS_ROW, 1, act_mbs)
    wq, ws, wm = mbs_quantize(w, MBS_ROW, 16, weight_mbs, grid="linear")
    ref = (
        mbs_dequant(xq, xs, xm, mb=MBS_ROW).float()
        @ mbs_dequant(wq, ws, wm, mb=MBS_ROW).float().T
    )
    return x, (xq, xs, xm), (wq, ws, wm), ref


@pytest.mark.parametrize("M", [1, 7, 300, 2048])
@pytest.mark.parametrize("N,K", [(1024, 4096), (6144, 4096), (4096, 12288)])
@pytest.mark.parametrize(
    "act_mbs,weight_mbs", [(True, True), (True, False), (False, True)]
)
def test_mbs_row_gemm_matches_dequant(M, N, K, act_mbs, weight_mbs):
    """GEMM of the per-row MBS operands = fp32 product of their dequantized
    values (up to fp32 summation order)."""
    _, a, w, ref = _operands(M, N, K, act_mbs, weight_mbs)
    out = mbs_row_gemm(*a, *w, out_dtype=torch.float32)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5 * ref.abs().max().item())


def test_mbs_row_linear_bias_and_dtype():
    """mbs_row_linear quantizes x itself, adds the bias and returns x's dtype."""
    x, a, w, ref = _operands(33, 1024, 4096, True, True)
    bias = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
    out = mbs_row_linear(x, *w, bias=bias)
    assert out.dtype == torch.bfloat16 and out.shape == (33, 1024)
    torch.testing.assert_close(out.float(), ref + bias.float(), rtol=1e-2, atol=1e-2)


def test_mbs_row_gemm_empty():
    _, a, w, _ = _operands(4, 1024, 4096, True, True)
    out = mbs_row_gemm(*(t[:0] if t is not None else None for t in a), *w)
    assert out.shape == (0, 1024)
    assert mbs_row_linear_a16(torch.empty(0, 4096, device="cuda"), *w).shape == (
        0,
        1024,
    )


@pytest.mark.parametrize("M", [1, 3, 16])
@pytest.mark.parametrize("N,K", [(1024, 4096), (1000, 640)])
@pytest.mark.parametrize(
    "act_mbs,weight_mbs", [(True, True), (True, False), (False, True)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_mbs_row_linear_a16_matches_two_kernels(M, N, K, act_mbs, weight_mbs, dtype):
    """Quantizing x inside the GEMM gives the result of quantizing it first, bit
    for bit under the same tiling (N and K need not fill the tiles)."""
    x, _, w, _ = _operands(M, N, K, act_mbs, weight_mbs)
    x = x.to(dtype)
    bias = torch.randn(N, device="cuda", dtype=dtype)
    tiles = {"BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 512, "num_warps": 4}
    tiles |= {"num_stages": 2, "waves_per_eu": 2, "cache_modifier": None}
    out = mbs_row_linear_a16(x, *w, bias, act_mbs, config=tiles)
    xq, xs, xm = mbs_quantize(x, MBS_ROW, 1, act_mbs)
    gemm_cfg = dict(tiles, BLOCK_SIZE_M=16, GROUP_SIZE_M=1, matrix_instr_nonkdim=16)
    gemm_cfg |= {"NUM_KSPLIT": 1, "SPLITK_BLOCK_SIZE": K}
    ref = mbs_row_gemm(xq, xs, xm, *w, bias, dtype, config=gemm_cfg)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_mbs_row_linear_few_rows():
    """A few rows take the one-kernel path, which matches the dequantized product."""
    x, _, w, ref = _operands(2, 6144, 4096, True, True)
    assert _mbs_row_a16_config(2, 6144, 4096) is not None
    assert _mbs_row_a16_config(4096, 6144, 4096) is None
    out = mbs_row_linear(x, *w)
    torch.testing.assert_close(out, mbs_row_linear_a16(x, *w), rtol=0, atol=0)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)


def test_mbs_row_linear_op_side_stream(monkeypatch):
    """On the side stream (aux_stream) the linear op quantizes x first for a few
    rows too; on the main stream it takes the one-kernel path."""
    x, _, w, _ = _operands(2, 6144, 4096, True, True)
    calls = []

    def a16(*args, **kwargs):
        calls.append(1)
        return mbs_row_linear_a16(*args, **kwargs)

    monkeypatch.setattr(mxfp4_mbs_utils, "mbs_row_linear_a16", a16)
    two = mbs_row_gemm(*mbs_quantize(x, MBS_ROW, 1, True), *w, None, x.dtype)
    side = aux_stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        out = torch.ops.vllm.mxfp4_mbs_row_linear(x, *w, None, True)
    torch.cuda.current_stream().wait_stream(side)
    assert not calls
    torch.testing.assert_close(out, two, rtol=0, atol=0)
    torch.ops.vllm.mxfp4_mbs_row_linear(x, *w, None, True)
    assert calls


@pytest.mark.parametrize("M,K", [(128, 4096), (8, 12288), (300, 640)])
def test_mbs_quantize_recip(M, K):
    """recip=True returns each row's 1/f (fp32) in place of its mantissa, codes
    and scales unchanged, in the one-pass and the split two-pass quantizer."""
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    x[::3] *= 9.0
    q, s, m = mbs_quantize(x, MBS_ROW, 1, True)
    qr, sr, r = mbs_quantize(x, MBS_ROW, 1, True, recip=True)
    assert torch.equal(q, qr) and torch.equal(s, sr)
    assert r.dtype == torch.float32 and r.shape == (M, 1)
    assert torch.equal(r.view(-1), mbs_recip(m))


@pytest.mark.parametrize("M", [1, 7, 300])
@pytest.mark.parametrize(
    "act_mbs,weight_mbs", [(True, True), (True, False), (False, True)]
)
def test_mbs_row_gemm_recip_matches_mantissas(M, act_mbs, weight_mbs):
    """Factors given as fp32 reciprocals give the mantissas' result bit for bit,
    with split-K (few rows) and without."""
    _, (xq, xs, xm), (wq, ws, wm), _ = _operands(M, 6144, 4096, act_mbs, weight_mbs)
    bias = torch.randn(6144, device="cuda", dtype=torch.bfloat16)
    ref = mbs_row_gemm(xq, xs, xm, wq, ws, wm, bias)
    out = mbs_row_gemm(xq, xs, mbs_recip(xm), wq, ws, mbs_recip(wm), bias)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("M", [2, 300])
def test_mbs_row_linear_recip_weights(M):
    """mbs_row_linear (one kernel for a few rows, two otherwise) is the same with
    the weight factors as mantissas or as mbs_recip."""
    x, _, (wq, ws, wm), _ = _operands(M, 6144, 4096, True, True)
    ref = mbs_row_linear(x, wq, ws, wm)
    out = mbs_row_linear(x, wq, ws, mbs_recip(wm))
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@triton.jit
def _fp4_pack_kernel(x_ptr, q_ptr, N: tl.constexpr, USE_CVT: tl.constexpr):
    q = _fp4_pack(tl.load(x_ptr + tl.arange(0, N)).reshape(1, N), 1, N, USE_CVT)
    tl.store(q_ptr + tl.arange(0, N // 2), q.reshape(N // 2).to(tl.int32))


@pytest.mark.skipif(not _has_fp4_cvt(), reason="needs the gfx950 fp4 conversion")
def test_fp4_pack_cvt_matches_code():
    """gfx950's v_cvt_scalef32_pk_fp4_f32 rounds as _fp4_code: grid values, ties,
    their neighbours, signed zeros, tiny and saturating magnitudes."""
    grid = torch.tensor(FP4_VALUES)
    ties = (grid[1:] + grid[:-1]) / 2
    pts = torch.cat([grid, ties, torch.tensor([1e-30, 0.1, 5.5, 6.5, 7.0, 1e30])])
    pts = torch.cat([pts, torch.nextafter(pts, pts + 1), torch.nextafter(pts, pts - 1)])
    vals = torch.cat([pts.clamp_min(0), -pts.clamp_min(0)])  # with -0.0
    n = triton.next_power_of_2(vals.numel())
    x = torch.zeros(n, device="cuda")
    x[: vals.numel()] = vals.cuda()
    q_cvt = torch.empty(n // 2, dtype=torch.int32, device="cuda")
    q_code = torch.empty_like(q_cvt)
    _fp4_pack_kernel[(1,)](x, q_cvt, N=n, USE_CVT=True)
    _fp4_pack_kernel[(1,)](x, q_code, N=n, USE_CVT=False)
    assert torch.equal(q_cvt & 0xFF, q_code & 0xFF)


def test_linear_dispatch():
    """Per-row MBS names reach linear layers (and MoE); macro blocks do not."""
    row = OnlineQuantizationConfig(
        QuantizationConfigArgs(linear="mxfp4_mbs_row", moe="mxfp4_mbs_row")
    )
    resolved = row.resolve_quant_method_cls(
        QKVParallelLinear, "model.layers.0.self_attn.qkv_proj"
    )
    assert resolved is not None and resolved[-1] is Mxfp4MbsRowOnlineLinearMethod
    targets = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={"*self_attn.o_proj": "mxfp4_mbs_row_w"})
    )
    resolved = targets.resolve_quant_method_cls(
        RowParallelLinear, "model.layers.0.self_attn.o_proj"
    )
    assert resolved is not None and resolved[-1] is Mxfp4MbsRowOnlineLinearMethod
    block = OnlineQuantizationConfig(QuantizationConfigArgs(linear="mxfp4_mbs"))
    with pytest.raises(ValueError, match="per row, linear layers"):
        block.resolve_quant_method_cls(
            RowParallelLinear, "model.layers.0.mlp.down_proj"
        )
