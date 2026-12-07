# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation-aware macro-scale selection (AMS) for per-row MXFP4 MBS weights.

AMS keeps the per-row MBS parameterization (`mxfp4_mbs_row`: one factor per
weight row and per token, applied in the GEMM epilogue) and the matched MBS
candidate grid f_j = 1 + j/16, but picks each weight row's factor by the output
error it causes on calibration activations instead of its own squared error:

    L(f) = dw(f) H dw(f)^T,   dw(f) = qdq(w * f) / f - w,   H = X^T X,

with X the layer's calibration inputs as the deployed activation quantizer
(static per-token factors) produces them. MBS-objective search is H = I.

Calibration in vLLM (see examples/features/quantization/mxfp4_ams_calibrate.py):
  1. load with an `mxfp4_mbs_row*` MoE and/or linear format and
     VLLM_MXFP4_AMS_CALIBRATE=1 (keeps the full-precision weights; eager mode);
  2. collective_rpc("ams_start") (AmsWorkerExtension) turns recording on in
     every worker, prompts run through the model, each MBS MoE layer stores its
     quantized expert inputs and each MBS linear layer accumulates H;
  3. collective_rpc("ams_finalize") builds H per expert and GEMM, picks the
     factors, requantizes the weights in place and saves the factors;
  4. later runs load them with VLLM_MXFP4_AMS_FACTORS=<dir>.
"""

import os
from dataclasses import dataclass, field

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW,
    _e8m0_even,
    _fp4_code,
    _fp4_value,
    mbs_dequant,
)
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

AMS_NCAND = 16


# ----------------------------------------------------------------------------
# Candidate quant-dequant (Triton)
# ----------------------------------------------------------------------------


@triton.jit
def _mbs_qdq_err_row_kernel(
    w_ptr,
    out_ptr,
    f_ptr,
    N,
    K,
    stride_wn,
    stride_on,
    CHUNK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROW_F: tl.constexpr,
):
    """Out = MXFP4(w * f) / f - w, the error of quantizing w with factor f per
    row (ROW_F: f [N]; else one f for every row). Same arithmetic as the
    per-row quantizer followed by mbs_dequant."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok = offs_n < N
    offs_k = pid_k * CHUNK + tl.arange(0, CHUNK)
    w = tl.load(
        w_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :],
        mask=row_ok[:, None],
        other=0.0,
    ).to(tl.float32)
    if ROW_F:
        f = tl.load(f_ptr + offs_n, mask=row_ok, other=1.0)
    else:
        f = tl.full((BLOCK_N,), 1.0, tl.float32) * tl.load(f_ptr)
    xs = w.reshape(BLOCK_N, CHUNK // 32, 32) * f[:, None, None]
    e = _e8m0_even(tl.max(tl.abs(xs), axis=2))
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale = (tl.maximum(e + 127, 0) << 23).to(tl.float32, bitcast=True)
    qx = xs * inv[:, :, None]
    val = _fp4_value(_fp4_code(tl.abs(qx))) * scale[:, :, None]
    deq = tl.math.div_rn(tl.where(qx < 0, -val, val), f[:, None, None])
    err = deq.reshape(BLOCK_N, CHUNK) - w
    tl.store(
        out_ptr + offs_n[:, None].to(tl.int64) * stride_on + offs_k[None, :],
        err,
        mask=row_ok[:, None],
    )


def mbs_qdq_err_row(w: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """fp32 [N, K] error MXFP4(w * f) / f - w; f a scalar tensor or [N]."""
    assert w.dim() == 2 and w.stride(1) == 1
    N, K = w.shape
    assert K % 128 == 0, K
    chunk = 256 if K % 256 == 0 else 128
    f = f.to(device=w.device, dtype=torch.float32).contiguous()
    out = torch.empty(N, K, dtype=torch.float32, device=w.device)
    block_n = 16
    grid = (triton.cdiv(N, block_n), K // chunk)
    _mbs_qdq_err_row_kernel[grid](
        w,
        out,
        f,
        N,
        K,
        w.stride(0),
        out.stride(0),
        CHUNK=chunk,
        BLOCK_N=block_n,
        ROW_F=f.numel() > 1,
        num_warps=4,
    )
    return out


def ams_candidate_losses(
    w: torch.Tensor, H: torch.Tensor | None, ncand: int = AMS_NCAND
) -> torch.Tensor:
    """[ncand, N] losses of the linear-grid candidates f_j = 1 + j/ncand:
    rowsum((dw H) * dw), or the squared error for H = None (MBS objective)."""
    w = w.float().contiguous()
    losses = []
    for j in range(ncand):
        f = torch.tensor(1.0 + j / ncand, device=w.device)
        dw = mbs_qdq_err_row(w, f)
        if H is None:
            losses.append(dw.square().sum(-1))
        else:
            losses.append((torch.mm(dw, H) * dw).sum(-1))
    return torch.stack(losses)


def ams_select_row_factors(
    w: torch.Tensor, H: torch.Tensor | None, ncand: int = AMS_NCAND
) -> torch.Tensor:
    """Per-row MBS mantissas (uint8 [N]) minimizing the AMS loss; ties go to
    the smaller factor, as argmin does."""
    assert 256 % ncand == 0, ncand
    j = ams_candidate_losses(w, H, ncand).argmin(0)
    return (j * (256 // ncand)).to(torch.uint8)


# ----------------------------------------------------------------------------
# Calibration recording
# ----------------------------------------------------------------------------

_recording = False


def ams_recording() -> bool:
    return _recording


@dataclass
class AmsRecorder:
    """Quantized inputs of one MBS MoE layer's two GEMMs, as the calibration
    forward passes feed them (codes, scales and factors, ~0.53 B per value)."""

    layer_name: str
    a1: list[tuple[torch.Tensor, ...]] = field(default_factory=list)
    a2: list[tuple[torch.Tensor, ...]] = field(default_factory=list)
    tokens: int = 0

    def record(
        self,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        a1: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        a2: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    ) -> None:
        if not _recording:
            return
        ids = topk_ids.to(torch.int64)
        if expert_map is not None:
            ids = expert_map[ids].to(torch.int64)  # -1: expert on another rank
        self.a1.append((*(t.clone() if t is not None else None for t in a1), ids))
        self.a2.append(tuple(t.clone() if t is not None else None for t in a2))
        self.tokens += topk_ids.shape[0]

    def grams(self, num_experts: int, k1: int, k2: int, experts: range):
        """Yield (local expert, H1 [k1, k1], H2 [k2, k2]) for `experts`, fp32."""
        x1 = [(mbs_dequant(q, s, m, mb=MBS_ROW), ids) for q, s, m, ids in self.a1]
        x2 = [mbs_dequant(q, s, m, mb=MBS_ROW) for q, s, m in self.a2]
        for e in experts:
            h1 = torch.zeros(k1, k1, dtype=torch.float32, device=x1[0][0].device)
            h2 = torch.zeros(k2, k2, dtype=torch.float32, device=x1[0][0].device)
            for (x, ids), y in zip(x1, x2):
                hit = ids == e  # [T, top_k]
                rows = hit.any(-1).nonzero().view(-1)
                if rows.numel():
                    xe = x[rows]
                    h1.addmm_(xe.T, xe)
                rows2 = hit.view(-1).nonzero().view(-1)
                if rows2.numel():
                    ye = y[rows2]
                    h2.addmm_(ye.T, ye)
            yield e, h1, h2

    def clear(self) -> None:
        self.a1.clear()
        self.a2.clear()
        self.tokens = 0


def _mbs_layers(model: torch.nn.Module):
    """(module, method) of the MBS MoE and linear layers recording AMS inputs."""
    from vllm.model_executor.layers.quantization.online.mxfp4_mbs import (
        Mxfp4MbsOnlineMoEMethod,
        Mxfp4MbsRowOnlineLinearMethod,
    )

    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if (
            isinstance(method, Mxfp4MbsOnlineMoEMethod)
            and method.ams_recorder
            or isinstance(method, Mxfp4MbsRowOnlineLinearMethod)
            and method.gram is not None
        ):
            yield module, method


def _layer_name(layer: torch.nn.Module) -> str:
    return getattr(layer, "layer_name", None) or layer.prefix


def _worker_model(worker) -> torch.nn.Module:
    runner = worker.model_runner
    return runner.get_model() if hasattr(runner, "get_model") else runner.model


def ams_rpc_start(worker) -> int:
    """collective_rpc: start recording; returns the number of MBS layers."""
    global _recording
    _recording = True
    return sum(1 for _ in _mbs_layers(_worker_model(worker)))


def ams_rpc_finalize(worker, out_dir: str, requantize: bool = True) -> dict:
    """collective_rpc: stop recording, pick AMS factors for every recorded MBS
    layer, save them to `out_dir` and (by default) requantize in place."""
    global _recording
    _recording = False
    os.makedirs(out_dir, exist_ok=True)
    stats = {"layers": 0, "rows": 0, "changed": 0}
    for layer, method in list(_mbs_layers(_worker_model(worker))):
        changed, rows = method.ams_requantize(layer, out_dir, requantize)
        stats["layers"] += 1
        stats["rows"] += rows
        stats["changed"] += changed
    return stats


def ams_rpc_heldout(worker, factor_dir: str) -> list[tuple[str, dict]]:
    """collective_rpc: stop recording and score the factors saved in factor_dir
    on the inputs recorded since (the `ams_heldout` of the MoE / linear method;
    MoE sums are keyed per GEMM, `w13_*` and `w2_*`)."""
    global _recording
    _recording = False
    return [
        (_layer_name(layer), method.ams_heldout(layer, factor_dir))
        for layer, method in list(_mbs_layers(_worker_model(worker)))
    ]


class AmsWorkerExtension:
    """worker_extension_cls for AMS calibration: collective_rpc("ams_start") and
    collective_rpc("ams_finalize", args=(out_dir,))."""

    def ams_start(self) -> int:
        return ams_rpc_start(self)

    def ams_finalize(self, out_dir: str, requantize: bool = True) -> dict:
        return ams_rpc_finalize(self, out_dir, requantize)

    def ams_heldout(self, factor_dir: str) -> list[tuple[str, dict]]:
        return ams_rpc_heldout(self, factor_dir)


def ams_factor_path(out_dir: str, layer_name: str, rank: int) -> str:
    return os.path.join(out_dir, f"{layer_name}.tp{rank}.pt")
