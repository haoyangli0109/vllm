# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 macro block scaling: quantization kernels against the torch reference."""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW,
    mbs_dequant,
    mbs_quant_ref,
    mbs_quantize,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs a GPU for Triton"
)


def _inputs(M: int, K: int, dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.float32)
    # Heavy-tailed rows and an all-zero macro block exercise the edge cases.
    x[::7] *= 40.0
    x[-1, :128] = 0.0
    return x.to(dtype)


@pytest.mark.parametrize("M,K", [(1, 256), (37, 1024), (130, 6144)])
@pytest.mark.parametrize("mb", [128, 256])
@pytest.mark.parametrize("ncand", [1, 16, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_mbs_quantize_matches_reference(M, K, mb, ncand, dtype):
    x = _inputs(M, K, dtype)
    q, s, m = mbs_quantize(x, mb=mb, ncand=ncand)
    q_ref, s_ref, m_ref = mbs_quant_ref(x, mb=mb, ncand=ncand)
    torch.testing.assert_close(m, m_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)


@pytest.mark.parametrize("M,K", [(5, 512), (64, 3072)])
def test_plain_mxfp4_has_unit_factors(M, K):
    x = _inputs(M, K, torch.bfloat16)
    q, s, m = mbs_quantize(x, mb=128, use_mbs=False)
    assert m is None
    q_ref, s_ref, _ = mbs_quant_ref(x, mb=128, use_mbs=False)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)


@pytest.mark.parametrize("M,K", [(37, 1024), (130, 6144), (1024, 3072)])
@pytest.mark.parametrize("mb", [128, 256])
@pytest.mark.parametrize("ncand", [1, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_mbs_quantize_is_deterministic(M, K, mb, ncand, dtype):
    x = _inputs(M, K, dtype)
    first = mbs_quantize(x, mb=mb, ncand=ncand)
    for _ in range(10):
        for out, ref in zip(mbs_quantize(x, mb=mb, ncand=ncand), first):
            assert torch.equal(out, ref)


def test_mbs_search_lowers_error():
    x = _inputs(256, 4096, torch.float32)
    errs = {}
    for name, kw in {
        "mxfp4": dict(use_mbs=False),
        "mbs_s": dict(ncand=1),
        "mbs_d16": dict(ncand=16),
    }.items():
        q, s, m = mbs_quantize(x, mb=128, **kw)
        errs[name] = (mbs_dequant(q, s, m, mb=128) - x).pow(2).sum().item()
    assert errs["mbs_d16"] <= errs["mbs_s"] < errs["mxfp4"], errs


def test_plain_matches_mxfp4_quantize():
    """MBS off is the MXFP4 that online `mxfp4` produces."""
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        mxfp4_quantize,
    )

    x = _inputs(96, 3072, torch.bfloat16)
    q_ref, s_ref = mxfp4_quantize(x)
    q, s, _ = mbs_quantize(x, mb=128, use_mbs=False)
    torch.testing.assert_close(q, q_ref.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(s, s_ref.view(torch.uint8), rtol=0, atol=0)


@pytest.mark.parametrize("M,K", [(1, 256), (3, 640), (37, 2560), (130, 6144), (1024, 3072)])
@pytest.mark.parametrize(
    "kw",
    [
        dict(ncand=1),
        dict(ncand=16),
        dict(ncand=16, grid="linear"),
        dict(ncand=256),
        dict(use_mbs=False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_mbs_quantize_per_row_matches_reference(M, K, kw, dtype):
    """One factor per row (the whole row is the macro block). A search over a
    whole row sums its squared error in another order than the reference, so
    two candidates within rounding of each other may swap; the codes must then
    match the reference quantized with the kernel's factors."""
    x = _inputs(M, K, dtype)
    q, s, m = mbs_quantize(x, mb=MBS_ROW, **kw)
    q_ref, s_ref, m_ref = mbs_quant_ref(x, mb=MBS_ROW, **kw)
    if m is not None:
        assert m.shape == (M, 1)
        if not torch.equal(m, m_ref):
            rows = (m != m_ref).view(-1).nonzero().view(-1)
            assert rows.numel() <= max(1, M // 100), rows.numel()
            xr = x[rows].float()

            def sse(factors):
                qq, ss, mm = mbs_quant_ref(xr, mb=MBS_ROW, factors=factors[rows])
                return (mbs_dequant(qq, ss, mm, mb=MBS_ROW) - xr).pow(2).sum(-1)

            torch.testing.assert_close(sse(m), sse(m_ref), rtol=1e-5, atol=0)
            q_ref, s_ref, _ = mbs_quant_ref(x, mb=MBS_ROW, factors=m)
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)


@pytest.mark.parametrize("M,K", [(5, 640), (64, 6144)])
def test_mbs_quantize_per_row_given_factors(M, K):
    """Per-row factors chosen elsewhere (e.g. by AMS) are applied as given."""
    x = _inputs(M, K, torch.bfloat16)
    factors = torch.randint(0, 256, (M,), dtype=torch.uint8, device="cuda")
    q, s, m = mbs_quantize(x, mb=MBS_ROW, factors=factors)
    q_ref, s_ref, _ = mbs_quant_ref(x, mb=MBS_ROW, factors=factors)
    assert torch.equal(m.view(-1), factors)
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(s, s_ref, rtol=0, atol=0)


@pytest.mark.parametrize("M,K", [(1, 6144), (37, 2560), (1024, 3072)])
@pytest.mark.parametrize("ncand", [1, 16])
def test_mbs_quantize_per_row_is_deterministic(M, K, ncand):
    x = _inputs(M, K, torch.bfloat16)
    first = mbs_quantize(x, mb=MBS_ROW, ncand=ncand)
    for _ in range(10):
        for out, ref in zip(mbs_quantize(x, mb=MBS_ROW, ncand=ncand), first):
            assert torch.equal(out, ref)


def test_mbs_per_row_search_lowers_error():
    """On Gaussian rows a per-row static factor only places the row maximum and
    can lose to plain MXFP4; the search beats it, and the linear grid holds
    f = 1, so it never loses to plain MXFP4."""
    x = _inputs(256, 4096, torch.float32)
    errs = {}
    for name, kw in {
        "mxfp4": dict(use_mbs=False),
        "mbs_s": dict(ncand=1),
        "mbs_d16": dict(ncand=16),
        "mbs_d16_linear": dict(ncand=16, grid="linear"),
    }.items():
        q, s, m = mbs_quantize(x, mb=MBS_ROW, **kw)
        errs[name] = (mbs_dequant(q, s, m, mb=MBS_ROW) - x).pow(2).sum().item()
    assert errs["mbs_d16"] <= errs["mbs_s"], errs
    assert errs["mbs_d16_linear"] <= errs["mxfp4"] * (1 + 1e-6), errs
