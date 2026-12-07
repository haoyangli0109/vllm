# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMS (activation-aware macro-scale selection) for per-row MXFP4 MBS weights."""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.mxfp4_ams import (
    AmsRecorder,
    ams_select_row_factors,
    mbs_qdq_err_row,
)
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


def _weight(N: int, K: int) -> torch.Tensor:
    torch.manual_seed(0)
    w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
    w[::5] *= 7.0
    return w


def _gram(K: int) -> torch.Tensor:
    """A Gram matrix with uneven channel energies and correlations."""
    torch.manual_seed(1)
    x = torch.randn(4 * K, K, device="cuda") * torch.rand(K, device="cuda").pow(3) * 10
    x[:, : K // 8] += x[:, K // 8 : K // 4]
    return x.T @ x


def _err_ref(w: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    q, s, mm = mbs_quant_ref(w, mb=MBS_ROW, factors=m)
    return mbs_dequant(q, s, mm, mb=MBS_ROW) - w.float()


@pytest.mark.parametrize("N,K", [(37, 640), (300, 2560), (64, 6144)])
def test_qdq_err_matches_reference(N, K):
    w = _weight(N, K)
    m = torch.randint(0, 256, (N,), dtype=torch.uint8, device="cuda")
    torch.testing.assert_close(
        mbs_qdq_err_row(w, 1.0 + m.float() / 256.0), _err_ref(w, m), rtol=0, atol=0
    )
    j = 5
    one = torch.full((N,), 16 * j, dtype=torch.uint8, device="cuda")
    torch.testing.assert_close(
        mbs_qdq_err_row(w, torch.tensor(1.0 + j / 16)), _err_ref(w, one), rtol=0, atol=0
    )


@pytest.mark.parametrize("N,K", [(37, 640), (300, 2560), (128, 6144)])
def test_ams_selection_is_the_float64_argmin(N, K):
    w, H = _weight(N, K), _gram(K)
    m = ams_select_row_factors(w, H)
    losses = []
    for j in range(16):
        dw = _err_ref(w, torch.full((N,), 16 * j, dtype=torch.uint8, device="cuda"))
        dw = dw.double()
        losses.append(((dw @ H.double()) * dw).sum(-1))
    losses = torch.stack(losses)
    best = losses.argmin(0)
    differ = (m.long() != 16 * best).nonzero().view(-1)
    # only float32 near-ties may disagree with the float64 order
    if differ.numel():
        picked = losses[m[differ].long() // 16, differ]
        torch.testing.assert_close(picked, losses[best[differ], differ], rtol=1e-6, atol=0)


@pytest.mark.parametrize("N,K", [(37, 640), (300, 2560)])
def test_identity_gram_is_the_mbs_objective(N, K):
    """H = None scores the squared error: the linear-grid MBS search."""
    w = _weight(N, K)
    _, _, m = mbs_quantize(w, mb=MBS_ROW, ncand=16, grid="linear")
    assert torch.equal(ams_select_row_factors(w, None), m.view(-1))


def test_recorder_grams():
    """Per-expert Gram matrices of both GEMM inputs from the recorded codes."""
    torch.manual_seed(2)
    E, top_k, K1, K2 = 6, 2, 256, 128
    rec = AmsRecorder("layer")
    import vllm.model_executor.layers.quantization.utils.mxfp4_ams as ams

    ams._recording = True
    try:
        chunks = []
        for T in (5, 9):
            x = torch.randn(T, K1, device="cuda", dtype=torch.bfloat16)
            y = torch.randn(T * top_k, K2, device="cuda", dtype=torch.bfloat16)
            ids = torch.stack([torch.randperm(E, device="cuda")[:top_k] for _ in range(T)])
            a1 = mbs_quantize(x, mb=MBS_ROW, ncand=1)
            a2 = mbs_quantize(y, mb=MBS_ROW, ncand=1)
            rec.record(ids.to(torch.int32), None, a1, a2)
            chunks.append((mbs_dequant(*a1, mb=MBS_ROW), mbs_dequant(*a2, mb=MBS_ROW), ids))
    finally:
        ams._recording = False
    assert rec.tokens == 14
    for e, h1, h2 in rec.grams(E, K1, K2, range(E)):
        x1 = torch.cat([x[(ids == e).any(-1)] for x, _, ids in chunks])
        x2 = torch.cat([y[(ids == e).view(-1)] for _, y, ids in chunks])
        torch.testing.assert_close(h1, x1.T @ x1, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(h2, x2.T @ x2, rtol=1e-5, atol=1e-4)
