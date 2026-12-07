# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online MXFP4 with macro block scaling (`mxfp4_mbs[<block>|_row][_a|_w]`) for MoE
and, per row (`mxfp4_mbs_row*`), for linear layers.

Weights are quantized once while loading, searching
`VLLM_MXFP4_MBS_WEIGHT_CANDIDATES` factors per macro block (MBS-D; per-row
factors on the `VLLM_MXFP4_MBS_WEIGHT_GRID` grid); activations take the static
factor (MBS-S) at runtime inside the Triton MBS MoE, or before the MXFP4 GEMM of
a linear layer. Works from bf16/fp16 checkpoints and, through the requantization
source, from quantized ones (e.g. the NVFP4 experts of MiniMax-M3.1).
"""

import os
from typing import TYPE_CHECKING

import torch
from torch.nn import Module

from vllm import envs
from vllm.config.quantization import QuantSpec, mxfp4_mbs_name
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.mxfp4_mbs_moe import (
    Mxfp4MbsTritonExperts,
    Mxfp4MbsWeights,
    make_mxfp4_mbs_moe_kernel,
    quantize_moe_weight_mxfp4_mbs,
)
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.online.moe_base import (
    OnlineMoEMethodBase,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_ams import (
    AmsRecorder,
    ams_factor_path,
    ams_recording,
    ams_select_row_factors,
    mbs_qdq_err_row,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW,
    mbs_dequant,
    mbs_quantize,
    mbs_recip,
    mbs_row_gemm,
    mbs_row_linear,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_mxfp4_mbs_key,
    kMxfp4Dynamic,
    kMxfp4Static,
)
from vllm.model_executor.utils import replace_parameter
from vllm.utils.torch_utils import aux_stream, direct_register_custom_op

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import RoutedExperts

logger = init_logger(__name__)


class Mxfp4MbsOnlineMoEMethod(OnlineMoEMethodBase):
    """MoE method for online MXFP4 with macro block scaling (W4A4)."""

    def __init__(self, *, moe: FusedMoEConfig, quant_spec: QuantSpec):
        super().__init__(moe)
        self.weight_key = quant_spec.weight or kMxfp4Static
        self.activation_key = quant_spec.activation or kMxfp4Dynamic
        self.weight_mbs = is_mxfp4_mbs_key(self.weight_key)
        mbs_key = self.weight_key if self.weight_mbs else self.activation_key
        assert mbs_key.scale2 is not None
        self.mb = mbs_key.scale2.group_shape.col
        self.unit_factors = envs.VLLM_MXFP4_MBS_UNIT_FACTORS
        if self.unit_factors:
            self.weight_mbs = False
        self.name = mxfp4_mbs_name(quant_spec)
        self.weight_block_size = [1, 32]
        self.ams_recorder: AmsRecorder | None = None
        self._ams_source: tuple[torch.Tensor, torch.Tensor] | None = None

        supported, reason = Mxfp4MbsTritonExperts.is_supported_config(
            Mxfp4MbsTritonExperts,
            self.moe,
            self.weight_key,
            self.activation_key,
            Mxfp4MbsTritonExperts.activation_format(),
        )
        if not supported:
            raise ValueError(f"{self.name} MoE is not supported here: {reason}")

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # Both GEMMs walk K in whole macro blocks of at least one MFMA step
        # (per-row factors: in MFMA steps of 128).
        step = max(self.mb, 128)
        if hidden_size % step or intermediate_size_per_partition % step:
            raise ValueError(
                f"{self.name} MoE needs the hidden ({hidden_size}) and per-rank "
                f"intermediate ({intermediate_size_per_partition}) sizes "
                f"divisible by {step}."
            )
        super().create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )
        layer.weight_block_size = [1, 32]

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        ncand = envs.VLLM_MXFP4_MBS_WEIGHT_CANDIDATES if self.weight_mbs else 1
        grid = envs.VLLM_MXFP4_MBS_WEIGHT_GRID if self.mb == MBS_ROW else "octave"
        ams = self.mb == MBS_ROW and self.weight_mbs
        factors = (
            self._load_ams_factors(layer)
            if ams and envs.VLLM_MXFP4_AMS_FACTORS
            else None
        )
        calibrate = ams and envs.VLLM_MXFP4_AMS_CALIBRATE and factors is None

        def quantize(experts: slice, w13_weight: torch.Tensor, w2_weight: torch.Tensor):
            self._zero_padding(layer, w13_weight, w2_weight)
            given = (
                (None, None)
                if factors is None
                else (factors["w13"][experts], factors["w2"][experts])
            )
            w13, w2 = (
                quantize_moe_weight_mxfp4_mbs(
                    w, self.mb, ncand, self.weight_mbs, grid=grid, factors=f
                )
                for w, f in zip((w13_weight, w2_weight), given)
            )
            if self.weight_mbs:
                return w13.q, w13.s, w13.m, w2.q, w2.s, w2.m
            return w13.q, w13.s, w2.q, w2.s

        if calibrate and self.requantization_source is None:
            # AMS scores the full-precision weights once calibration is done;
            # without a requantization source they are the parameters replaced here.
            self._ams_source = (
                layer.w13_weight.detach().to("cpu"),
                layer.w2_weight.detach().to("cpu"),
            )
        quantized = self._quantize_by_experts(layer, quantize)
        if self.weight_mbs:
            w13 = Mxfp4MbsWeights(*quantized[:3])
            w2 = Mxfp4MbsWeights(*quantized[3:])
        else:
            w13 = Mxfp4MbsWeights(*quantized[:2], m=None)
            w2 = Mxfp4MbsWeights(*quantized[2:], m=None)

        layer.w13_input_scale = None
        layer.w2_input_scale = None
        replace_parameter(layer, "w13_weight", w13.q)
        replace_parameter(layer, "w2_weight", w2.q)
        replace_parameter(layer, "w13_weight_scale", w13.s)
        replace_parameter(layer, "w2_weight_scale", w2.s)
        layer.w13_weight_mbs = w13.m
        layer.w2_weight_mbs = w2.m
        if not calibrate:
            self.release_requantization_source_weights(layer)

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = make_mxfp4_mbs_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            weight_key=self.weight_key,
            activation_key=self.activation_key,
            routing_tables=layer._expert_routing_tables(),
        )
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)
        if self.unit_factors:
            self.moe_kernel.fused_experts.act_mbs = False
        if calibrate:
            self.ams_recorder = AmsRecorder(layer.layer_name)
            self.moe_kernel.fused_experts.recorder = self.ams_recorder
        logger.info_once(
            "MoE experts quantized online to %s (macro block %s, weight factors %s).",
            self.name
            + (" with unit factors (plain MXFP4)" if self.unit_factors else ""),
            "row" if self.mb == MBS_ROW else self.mb,
            "from AMS calibration"
            if factors is not None
            else f"searched over {ncand} candidates"
            + (f", {grid} grid" if self.mb == MBS_ROW and ncand > 1 else "")
            + ("; recording AMS calibration inputs" if calibrate else ""),
        )
        layer._already_called_process_weights_after_loading = True

    def _quantize_by_experts(self, layer: Module, quantize) -> tuple[torch.Tensor, ...]:
        """quantize_weights, with the group's expert slice passed to `quantize`."""
        num_experts = layer.local_num_experts
        outputs: list[torch.Tensor] | None = None
        for experts, w13, w2 in self.iter_weights_for_quantization(layer):
            quantized = quantize(experts, w13, w2)
            if outputs is None:
                if w13.shape[0] == num_experts:
                    return quantized
                outputs = [t.new_empty((num_experts, *t.shape[1:])) for t in quantized]
            for output, tensor in zip(outputs, quantized):
                output[experts] = tensor
        assert outputs is not None
        return tuple(outputs)

    def _ams_path(self, layer: Module, out_dir: str) -> str:
        pc = self.moe.moe_parallel_config
        return ams_factor_path(
            out_dir, f"{layer.layer_name}.ep{pc.ep_rank}", pc.tp_rank
        )

    def _load_ams_factors(self, layer: Module) -> dict[str, torch.Tensor]:
        path = self._ams_path(layer, envs.VLLM_MXFP4_AMS_FACTORS)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"VLLM_MXFP4_AMS_FACTORS: no AMS factors for {layer.layer_name} at "
                f"{path}; calibrate with the same parallel layout first."
            )
        saved = torch.load(path, map_location="cpu")
        factors = {k: saved[k].to(torch.uint8).cuda() for k in ("w13", "w2")}
        assert factors["w13"].shape[0] == layer.local_num_experts, (
            path,
            factors["w13"].shape,
            layer.local_num_experts,
        )
        return factors

    def _ams_source_chunks(self, layer: Module, experts_per_chunk: int = 16):
        """(experts, w13, w2) in full precision, as the online quantization saw them."""
        if self.requantization_source is not None:
            # The source reads its parameters by the names the quantized weights
            # took over: put them back while it dequantizes (into new tensors).
            current = {
                name: layer._parameters.get(name)
                for name in self.requantization_source_parameters
            }
            try:
                for name, param in self.requantization_source_parameters.items():
                    layer._parameters[name] = param
                chunks = list(self.iter_weights_for_quantization(layer))
            finally:
                for name, param in current.items():
                    layer._parameters[name] = param
            yield from chunks
            return
        assert self._ams_source is not None, "no full-precision weights kept"
        w13_all, w2_all = self._ams_source
        for start in range(0, w13_all.shape[0], experts_per_chunk):
            stop = min(start + experts_per_chunk, w13_all.shape[0])
            yield (
                slice(start, stop),
                w13_all[start:stop].to(layer.w13_weight.device),
                w2_all[start:stop].to(layer.w13_weight.device),
            )

    def ams_heldout(self, layer: Module, factor_dir: str) -> dict[str, float]:
        """Held-out check of saved factors: with H from the inputs recorded since
        (other text than the calibration's), the output error energy
        sum_rows dw H dw^T of the MBS-objective and the AMS factors, the signal
        energy sum_rows w H w^T, and the plain weight squared errors, summed
        over the layer's experts per GEMM. The weights are not changed."""
        rec = self.ams_recorder
        assert rec is not None and rec.a1, f"{layer.layer_name}: nothing recorded"
        saved = torch.load(self._ams_path(layer, factor_dir), map_location="cpu")
        device = layer.w13_weight.device
        factors = {
            gemm: {
                kind: saved[prefix + gemm].to(device)
                for kind, prefix in (("mbs", "mbs_"), ("ams", ""))
            }
            for gemm in ("w13", "w2")
        }
        num_experts = layer.local_num_experts
        k1, k2 = 2 * layer.w13_weight.shape[2], 2 * layer.w2_weight.shape[2]
        chunks = self._ams_source_chunks(layer)
        grams = rec.grams(num_experts, k1, k2, range(num_experts))
        sums = {
            f"{g}_{q}": 0.0
            for g in ("w13", "w2")
            for q in ("signal", "out_mbs", "out_ams", "w_mbs", "w_ams")
        }
        for experts, w13, w2 in chunks:
            self._zero_padding(layer, w13, w2)
            for i in range(experts.stop - experts.start):
                e, h1, h2 = next(grams)
                for gemm, w, h in (("w13", w13[i], h1), ("w2", w2[i], h2)):
                    wf = w.float().contiguous()
                    sums[f"{gemm}_signal"] += float((torch.mm(wf, h) * wf).sum())
                    for kind in ("mbs", "ams"):
                        f = 1.0 + factors[gemm][kind][e].float() / 256.0
                        dw = mbs_qdq_err_row(wf, f)
                        sums[f"{gemm}_out_{kind}"] += float(
                            (torch.mm(dw, h) * dw).sum()
                        )
                        sums[f"{gemm}_w_{kind}"] += float(dw.square().sum())
        rec.clear()
        return sums

    def ams_requantize(
        self, layer: Module, out_dir: str, requantize: bool = True
    ) -> tuple[int, int]:
        """Pick AMS factors from the recorded inputs, save them, and requantize
        the experts in place (the parameters keep their storage). Experts no
        calibration token reached keep the MBS-objective (squared error) choice.
        Returns (rows whose factor changed, rows)."""
        rec = self.ams_recorder
        assert rec is not None and rec.a1, f"{layer.layer_name}: nothing recorded"
        num_experts = layer.local_num_experts
        chunks = self._ams_source_chunks(layer)
        k1, k2 = 2 * layer.w13_weight.shape[2], 2 * layer.w2_weight.shape[2]
        old13 = layer.w13_weight_mbs[:, 0, :].clone()
        old2 = layer.w2_weight_mbs[:, 0, :].clone()
        f13 = torch.empty_like(old13)
        f2 = torch.empty_like(old2)
        grams = rec.grams(num_experts, k1, k2, range(num_experts))
        fallback = 0
        for experts, w13, w2 in chunks:
            self._zero_padding(layer, w13, w2)
            for i in range(experts.stop - experts.start):
                e, h1, h2 = next(grams)
                assert e == experts.start + i, (e, experts)
                empty1, empty2 = not bool(h1.any()), not bool(h2.any())
                f13[e] = ams_select_row_factors(w13[i], None if empty1 else h1)
                f2[e] = ams_select_row_factors(w2[i], None if empty2 else h2)
                fallback += int(empty1) + int(empty2)
            if requantize:
                for w, f, q, s, m in (
                    (
                        w13,
                        f13,
                        layer.w13_weight,
                        layer.w13_weight_scale,
                        layer.w13_weight_mbs,
                    ),
                    (
                        w2,
                        f2,
                        layer.w2_weight,
                        layer.w2_weight_scale,
                        layer.w2_weight_mbs,
                    ),
                ):
                    qw = quantize_moe_weight_mxfp4_mbs(
                        w, MBS_ROW, 1, True, factors=f[experts]
                    )
                    q.data[experts].copy_(qw.q)
                    s.data[experts].copy_(qw.s)
                    m[experts].copy_(qw.m)
        torch.save(
            {
                "w13": f13.cpu(),
                "w2": f2.cpu(),
                "mbs_w13": old13.cpu(),
                "mbs_w2": old2.cpu(),
                "tokens": rec.tokens,
                "fallback_experts": fallback,
            },
            self._ams_path(layer, out_dir),
        )
        changed = int((f13 != old13).sum()) + int((f2 != old2).sum())
        rec.clear()
        if requantize:
            self.release_requantization_source_weights(layer)
            self._ams_source = None
            self.ams_recorder = None
            self.moe_kernel.fused_experts.recorder = None
        return changed, f13.numel() + f2.numel()

    def get_fused_moe_quant_config(
        self, layer: "RoutedExperts | Module"
    ) -> FusedMoEQuantConfig | None:
        return FusedMoEQuantConfig.make(
            quant_dtype=None,
            weight_dtype="mxfp4",
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
        )


def _mbs_row_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_mbs: torch.Tensor | None,
    bias: torch.Tensor | None,
    act_mbs: bool,
) -> torch.Tensor:
    # Work on the side stream (shared experts beside the routed ones) overlaps
    # the main stream, so the few-row one-kernel path gains nothing there, and
    # its fewer graph nodes can tip ROCm's graph scheduler (16+ segments under
    # 8 nodes on average) into its classic path, which submits node by node
    # and serializes the streams.
    side = aux_stream()
    one_kernel = side is None or torch.cuda.current_stream() != side
    return mbs_row_linear(
        x, weight, weight_scale, weight_mbs, bias, act_mbs, one_kernel
    )


def _mbs_row_linear_op_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_mbs: torch.Tensor | None,
    bias: torch.Tensor | None,
    act_mbs: bool,
) -> torch.Tensor:
    return x.new_empty(x.shape[0], weight.shape[0])


direct_register_custom_op(
    op_name="mxfp4_mbs_row_linear",
    op_func=_mbs_row_linear_op,
    fake_impl=_mbs_row_linear_op_fake,
)


class Mxfp4MbsRowOnlineLinearMethod(OnlineLinearBase):
    """Linear method for per-row MXFP4 macro block scaling (`mxfp4_mbs_row[_a|_w]`,
    W4A4): one factor per weight row, searched while loading (or given by AMS
    calibration), and one static factor per token; both are divided out after
    the MXFP4 GEMM."""

    def __init__(self, quant_spec: QuantSpec):
        super().__init__()
        weight_key = quant_spec.weight or kMxfp4Static
        activation_key = quant_spec.activation or kMxfp4Dynamic
        self.weight_mbs = is_mxfp4_mbs_key(weight_key)
        self.act_mbs = is_mxfp4_mbs_key(activation_key)
        if envs.VLLM_MXFP4_MBS_UNIT_FACTORS:
            self.weight_mbs = self.act_mbs = False
        self.name = mxfp4_mbs_name(quant_spec)
        # AMS calibration: sum of x^T x over the quantized inputs, and the
        # full-precision weight the factors are scored on.
        self.gram: torch.Tensor | None = None
        self.tokens = 0
        self._ams_source: torch.Tensor | None = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if input_size_per_partition % 128:
            raise ValueError(
                f"{self.name} linear needs the per-rank input size "
                f"({input_size_per_partition}) divisible by 128."
            )
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        ncand = envs.VLLM_MXFP4_MBS_WEIGHT_CANDIDATES if self.weight_mbs else 1
        factors = (
            self._load_ams_factors(layer)
            if self.weight_mbs and envs.VLLM_MXFP4_AMS_FACTORS
            else None
        )
        calibrate = (
            self.weight_mbs and envs.VLLM_MXFP4_AMS_CALIBRATE and factors is None
        )
        weight = self.get_weight_for_quantization(layer).contiguous()
        if calibrate:
            self._ams_source = weight.detach().to("cpu")
            self.gram = torch.zeros(
                weight.shape[1],
                weight.shape[1],
                dtype=torch.float32,
                device=weight.device,
            )
        q, s, m = mbs_quantize(
            weight,
            MBS_ROW,
            ncand,
            self.weight_mbs,
            grid=envs.VLLM_MXFP4_MBS_WEIGHT_GRID,
            factors=factors,
        )
        layer.input_scale = None
        replace_parameter(layer, "weight", q)
        replace_parameter(layer, "weight_scale", s)
        layer.weight_mbs = m
        # the GEMM reads 1/f; the mantissas stay for AMS
        layer.weight_mbs_recip = mbs_recip(m)
        if not calibrate:
            self.release_requantization_source_weights(layer)
        unit = not self.weight_mbs and not self.act_mbs
        logger.info_once(
            "Linear layers quantized online to %s (weight factors %s).",
            self.name + (" with unit factors (plain MXFP4)" if unit else ""),
            "from AMS calibration"
            if factors is not None
            else f"searched over {ncand} candidates, "
            f"{envs.VLLM_MXFP4_MBS_WEIGHT_GRID} grid"
            + ("; recording AMS calibration inputs" if calibrate else ""),
        )
        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        if self.gram is None:
            y = torch.ops.vllm.mxfp4_mbs_row_linear(
                x2,
                layer.weight,
                layer.weight_scale,
                layer.weight_mbs_recip,
                bias,
                self.act_mbs,
            )
        else:  # AMS calibration runs eagerly
            xq, xs, xm = mbs_quantize(x2, MBS_ROW, 1, self.act_mbs)
            if ams_recording():
                xd = mbs_dequant(xq, xs, xm, mb=MBS_ROW).float()
                self.gram.addmm_(xd.T, xd)
                self.tokens += x2.shape[0]
            y = mbs_row_gemm(
                xq,
                xs,
                xm,
                layer.weight,
                layer.weight_scale,
                layer.weight_mbs,
                bias,
                x2.dtype,
            )
        return y.reshape(*x.shape[:-1], y.shape[-1])

    def _ams_path(self, layer: Module, out_dir: str) -> str:
        return ams_factor_path(out_dir, layer.prefix, get_tensor_model_parallel_rank())

    def _load_ams_factors(self, layer: Module) -> torch.Tensor:
        path = self._ams_path(layer, envs.VLLM_MXFP4_AMS_FACTORS)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"VLLM_MXFP4_AMS_FACTORS: no AMS factors for {layer.prefix} at "
                f"{path}; calibrate with the same parallel layout first."
            )
        return torch.load(path, map_location="cpu")["w"].to(torch.uint8).cuda()

    def ams_requantize(
        self, layer: Module, out_dir: str, requantize: bool = True
    ) -> tuple[int, int]:
        """Pick AMS factors from the accumulated inputs, save them and (by
        default) requantize in place; no recorded token keeps the MBS choice.
        Returns (rows whose factor changed, rows)."""
        assert self.gram is not None and self._ams_source is not None
        w = self._ams_source.to(layer.weight.device)
        old = layer.weight_mbs.view(-1).clone()
        f = ams_select_row_factors(w, self.gram if self.tokens else None)
        if requantize:
            q, s, m = mbs_quantize(w, MBS_ROW, 1, True, factors=f)
            layer.weight.data.copy_(q)
            layer.weight_scale.data.copy_(s)
            layer.weight_mbs.copy_(m)
            layer.weight_mbs_recip.copy_(mbs_recip(m))
        torch.save(
            {"w": f.cpu(), "mbs_w": old.cpu(), "tokens": self.tokens},
            self._ams_path(layer, out_dir),
        )
        changed = int((f != old).sum())
        self.tokens = 0
        self.gram.zero_()
        if requantize:
            self.release_requantization_source_weights(layer)
            self._ams_source = None
            self.gram = None
        return changed, f.numel()

    def ams_heldout(self, layer: Module, factor_dir: str) -> dict[str, float]:
        """Held-out check of saved factors with H from the inputs accumulated
        since: signal sum w H w^T, output error sum dw H dw^T and weight squared
        error of the MBS-objective and the AMS factors. Weights are unchanged."""
        assert self.gram is not None and self._ams_source is not None
        saved = torch.load(self._ams_path(layer, factor_dir), map_location="cpu")
        w = self._ams_source.to(layer.weight.device).float().contiguous()
        H = self.gram
        sums = {"signal": float((torch.mm(w, H) * w).sum())}
        for kind, key in (("mbs", "mbs_w"), ("ams", "w")):
            f = 1.0 + saved[key].to(w.device).float() / 256.0
            dw = mbs_qdq_err_row(w, f)
            sums[f"out_{kind}"] = float((torch.mm(dw, H) * dw).sum())
            sums[f"w_{kind}"] = float(dw.square().sum())
        self.tokens = 0
        self.gram.zero_()
        return sums
