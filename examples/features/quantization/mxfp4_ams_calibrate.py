# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMS calibration for per-row MXFP4 macro-block-scaled weights (MoE experts
and/or linear layers).

AMS (activation-aware macro-scale selection) picks each weight row's MBS factor
on the grid f = 1 + j/16 by the output error on calibration inputs,
dw(f) H dw(f)^T with H = X^T X, instead of the row's own squared error. The
runtime format and kernels are those of `mxfp4_mbs_row`; only the factors
differ. This script records the layers' quantized inputs on Pile text (the
model runs the matched MBS baseline meanwhile: squared-error factors on the
same grid), picks the factors and saves them:

    python examples/features/quantization/mxfp4_ams_calibrate.py \
        --model MiniMaxAI/MiniMax-M3.1-Flash --tensor-parallel-size 4 \
        --out ams_factors

Then load them with the same format and parallel layout:

    VLLM_MXFP4_AMS_FACTORS=ams_factors vllm serve MiniMaxAI/MiniMax-M3.1-Flash \
        --tensor-parallel-size 4 --language-model-only \
        --quantization-config '{"moe": "mxfp4_mbs_row"}'

Unquantized (BF16) checkpoints need `--quantization online` in both commands,
otherwise the formats are not applied. Linear layers (W4A4 for all of them, as
in the AMS paper) take `--linear-format mxfp4_mbs_row` here and
`"linear": "mxfp4_mbs_row"` in the quantization config, e.g. for Qwen3-8B:

    python examples/features/quantization/mxfp4_ams_calibrate.py \
        --model Qwen/Qwen3-8B --quantization online --moe-format none \
        --linear-format mxfp4_mbs_row --out ams_factors
"""

import argparse
import io
import json
import os
import time


def pile_texts(n: int) -> list[str]:
    """The first n documents of the Pile validation set (pile-val-backup)."""
    import zstandard
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "mit-han-lab/pile-val-backup", "val.jsonl.zst", repo_type="dataset"
    )
    texts = []
    with open(path, "rb") as fh:
        reader = io.TextIOWrapper(
            zstandard.ZstdDecompressor().stream_reader(fh), "utf-8"
        )
        while len(texts) < n:
            line = reader.readline()
            if not line:
                break
            texts.append(json.loads(line)["text"])
    return texts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="directory for the factors")
    ap.add_argument("--moe-format", default="mxfp4_mbs_row", help="or 'none'")
    ap.add_argument(
        "--linear-format", default=None, help="e.g. mxfp4_mbs_row (default: none)"
    )
    ap.add_argument(
        "--ignore",
        nargs="*",
        default=[],
        help="layers to keep unquantized (fnmatch patterns, e.g. '*mlp.gate')",
    )
    ap.add_argument(
        "--quantization",
        default=None,
        help="'online' for unquantized checkpoints (default: the checkpoint's own)",
    )
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--enable-expert-parallel", action="store_true")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    ap.add_argument("--language-model-only", action="store_true")
    ap.add_argument(
        "--chat",
        action="store_true",
        help="feed each document as a chat turn (short system prompt, the text as the "
        "user message): for chat models, whose activations on raw text are atypical",
    )
    args = ap.parse_args()

    # Workers inherit the environment: set it before vLLM starts them.
    os.environ["VLLM_MXFP4_AMS_CALIBRATE"] = "1"
    os.environ.setdefault("VLLM_MXFP4_MBS_WEIGHT_GRID", "linear")
    os.environ.pop("VLLM_MXFP4_AMS_FACTORS", None)

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    quantization_config: dict = {"ignore": args.ignore}
    if args.moe_format != "none":
        quantization_config["moe"] = args.moe_format
    if args.linear_format is not None:
        quantization_config["linear"] = args.linear_format
    t0 = time.time()
    llm = LLM(
        args.model,
        quantization=args.quantization,
        quantization_config=quantization_config,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_expert_parallel=args.enable_expert_parallel,
        language_model_only=args.language_model_only,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=args.seqlen + (256 if args.chat else 16),
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        worker_extension_cls=(
            "vllm.model_executor.layers.quantization.utils.mxfp4_ams.AmsWorkerExtension"
        ),
    )
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)

    tok = llm.get_tokenizer()
    texts = pile_texts(args.samples)
    if args.chat:
        prompts = []
        for text in texts:
            ids = tok(text, add_special_tokens=False)["input_ids"][: args.seqlen]
            turn = tok.apply_chat_template(
                [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": tok.decode(ids)},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts.append(
                TokensPrompt(
                    prompt_token_ids=tok(turn, add_special_tokens=False)["input_ids"]
                )
            )
    else:
        prompts = [
            TokensPrompt(
                prompt_token_ids=tok(text, truncation=True, max_length=args.seqlen)[
                    "input_ids"
                ]
            )
            for text in texts
        ]
    tokens = sum(len(p["prompt_token_ids"]) for p in prompts)
    layers = llm.collective_rpc("ams_start")
    if not layers[0]:
        raise SystemExit(
            f"no layers to calibrate with {quantization_config}; "
            "for an unquantized checkpoint pass --quantization online"
        )
    print(f"recording {layers[0]} MBS layers per rank over {tokens} tokens", flush=True)
    t1 = time.time()
    llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0))
    print(f"calibration forward {time.time() - t1:.0f}s", flush=True)
    t2 = time.time()
    stats = llm.collective_rpc("ams_finalize", args=(args.out,))
    print(f"factor search and requantization {time.time() - t2:.0f}s", flush=True)
    rows = sum(s["rows"] for s in stats)
    changed = sum(s["changed"] for s in stats)
    print(
        f"{stats[0]['layers']} layers per rank; AMS chose a factor other than the "
        f"MBS-objective one on {changed}/{rows} rows ({changed / rows:.1%})",
        flush=True,
    )
    with open(os.path.join(args.out, "calibration.json"), "w") as fh:
        json.dump(
            {
                "model": args.model,
                "moe_format": args.moe_format,
                "linear_format": args.linear_format,
                "ignore": args.ignore,
                "tensor_parallel_size": args.tensor_parallel_size,
                "enable_expert_parallel": args.enable_expert_parallel,
                "samples": len(prompts),
                "tokens": tokens,
                "seqlen": args.seqlen,
                "chat": args.chat,
                "weight_grid": os.environ["VLLM_MXFP4_MBS_WEIGHT_GRID"],
                "rows": rows,
                "changed": changed,
            },
            fh,
            indent=1,
        )


if __name__ == "__main__":
    main()
