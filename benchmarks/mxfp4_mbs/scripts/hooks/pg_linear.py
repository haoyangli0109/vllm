"""MBS_PG=<mb> (installed by sitecustomize.py): linear layers of the per-row MXFP4 MBS method
(`mxfp4_mbs_row`) take factors per macro block of mb k instead. Weights get the MBS-D factors of
the MoE macro block path (searched over VLLM_MXFP4_MBS_WEIGHT_CANDIDATES on the octave grid),
activations MBS-S.

Kernels: macro blocks of 128 / 256 k run scripts/pg_fast.py (preshuffled weights, ratios of
consecutive factors, configs of results/block_sizes/pgf_configs.json; where a config says A16,
one kernel that quantizes x itself); MBS_PG_IMPL=bench, and
macro blocks of 64 / 32 k, the experimental kernels of scripts/bench_block_sizes.py at the form
and config that results/block_sizes/bench.jsonl found fastest for the layer shape (shapes it
did not measure: form 1 at the production config). Either way a GEMM takes the config of its
layer shape at a measured M near its own (FAST_BUCKETS / BUCKETS; pg_fast.fit_config adapts
the tile rows to the actual M)."""
import json
import os
import sys

import torch

D = "/home/haoyanli/a121_quark/mbs_ams"
BUCKETS = ((4, 1), (48, 16), (256, 128), (2048, 1024))  # (largest M, measured M); above: 8192
FAST_BUCKETS = ((4, 1), (16, 16), (32, 32), (64, 64), (256, 128), (2048, 1024))


def bucket(M, buckets=BUCKETS):
    return next((b for top, b in buckets if M <= top), 8192)


def install(module):
    sys.path.append(f"{D}/scripts")
    mb = int(os.environ["MBS_PG"])
    fast = mb in (128, 256) and os.environ.get("MBS_PG_IMPL", "fast") == "fast"
    if fast:
        import pg_fast as pgf
        from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import mbs_quant_ref
    else:
        import bench_block_sizes as bbs
        mbs_quant_ref = bbs.mbs_quant_ref
        best = {}
        with open(f"{D}/results/block_sizes/bench.jsonl") as f:
            for line in f:
                r = json.loads(line)
                form, cname = r["mk"][f"mb{mb}"]["how"].split(" ", 1)
                best[(r["N"], r["K"], r["M"])] = (int(form[1]), form.endswith("m"), cname)
    chosen = {}
    buckets = FAST_BUCKETS if fast else BUCKETS

    def choose(M, N, K):
        bm = bucket(M, buckets)
        if (bm, N, K) not in chosen:
            if fast:
                chosen[(bm, N, K)] = pgf.select_config(bm, N, K, mb)
            else:
                form, masked, cname = best.get((N, K, bm), (1, mb < 128, "prod"))
                chosen[(bm, N, K)] = (form, masked, bbs.variants(bm, N, K, mb, form)[cname])
        return chosen[(bm, N, K)]

    def pg_linear(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_m: torch.Tensor,
        weight_recip: torch.Tensor,
    ) -> torch.Tensor:
        (M, K), N = x.shape, weight.shape[0]
        if M == 0:
            return x.new_empty(0, N)
        if fast:
            cfg = pgf.fit_config(choose(M, N, K), M, bucket(M, buckets))
            W = {"q": weight, "s": weight_scale, "ratio": weight_m, "rcp": weight_recip}
            if cfg.get("A16"):
                return pgf.pgf_linear_a16(x, W, mb, cfg, x.dtype)
            return pgf.pgf_gemm(pgf.pgf_quantize(x, mb), W, mb, cfg, x.dtype)
        form, masked, cfg = choose(M, N, K)
        xq, xs, xf = bbs.pg_quantize(x, mb, recip=form >= 1)
        wf = weight_recip if form >= 1 else weight_m
        return bbs.pg_gemm(xq, xs, xf, weight, weight_scale, wf, mb, masked, form, x.dtype, cfg)[0]

    def pg_linear_fake(x, weight, weight_scale, weight_m, weight_recip):
        return x.new_empty(x.shape[0], weight.shape[0])

    module.direct_register_custom_op(
        op_name="mxfp4_mbs_pg_linear", op_func=pg_linear, fake_impl=pg_linear_fake
    )

    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        weight = self.get_weight_for_quantization(layer).contiguous()
        if weight.shape[1] % max(mb, 128):
            raise ValueError(f"MBS_PG={mb}: input size {weight.shape[1]} is not whole macro blocks")
        if fast and weight.shape[0] % 32:
            raise ValueError(f"MBS_PG={mb}: output size {weight.shape[0]} is not a multiple of 32")
        ncand = module.envs.VLLM_MXFP4_MBS_WEIGHT_CANDIDATES if self.weight_mbs else 1
        q, s, m = mbs_quant_ref(weight, mb, ncand, self.weight_mbs, grid="octave")
        layer.input_scale = None
        if fast:
            W = pgf.pgf_weight(q, s, m)
            module.replace_parameter(layer, "weight", W["q"])
            module.replace_parameter(layer, "weight_scale", W["s"])
            layer.weight_mbs_t, layer.weight_mbs_recip_t = W["ratio"], W["rcp"]
        else:
            module.replace_parameter(layer, "weight", q)
            module.replace_parameter(layer, "weight_scale", s)
            layer.weight_mbs_t = m.t().contiguous()
            layer.weight_mbs_recip_t = (1.0 / (1.0 + m.float() / 256.0)).t().contiguous()
        self.release_requantization_source_weights(layer)
        module.logger.info_once(
            "MBS_PG: linear layers take macro blocks of %d k (weight factors searched over %d "
            "candidates, octave grid; %s kernels).", mb, ncand, "pg_fast" if fast else "bench_block_sizes")
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer, x, bias=None):
        assert bias is None, "MBS_PG: linear layers with a bias are not supported"
        x2 = x.reshape(-1, x.shape[-1])
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        y = torch.ops.vllm.mxfp4_mbs_pg_linear(
            x2, layer.weight, layer.weight_scale, layer.weight_mbs_t, layer.weight_mbs_recip_t
        )
        return y.reshape(*x.shape[:-1], y.shape[-1])

    cls = module.Mxfp4MbsRowOnlineLinearMethod
    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply
