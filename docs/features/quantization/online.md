# Online Quantization

Online quantization lets you take a BF16/FP16 model and quantize its Linear
and MoE weights to lower precision (such as FP8) at load time, without needing
a pre-quantized checkpoint or calibration data. Weights are converted during
model loading and activations are dynamically scaled during each forward pass.

## Quick Start

Pass a scheme name to the `quantization` parameter:

```python
from vllm import LLM

# Per-tensor FP8 quantization (one scale per weight tensor)
llm = LLM("meta-llama/Llama-3.1-8B", quantization="fp8_per_tensor")

# Per-block FP8 quantization (128x128 block scaling for weights and 1x128 block scaling for activations)
llm = LLM("meta-llama/Llama-3.1-8B", quantization="fp8_per_block")

# MXFP8 quantization for weights and activations
llm = LLM("meta-llama/Llama-3.1-8B", quantization="mxfp8")

# MXFP4 weight; activation quantization depends on the `linear_backend` picked
llm = LLM("meta-llama/Llama-3.1-8B", quantization="mxfp4")

# MXFP4 MOE-only weight and activation quantization
llm = LLM(
    "Qwen/Qwen3.5-35B-A3B",
    quantization="mxfp4",
    quantization_config={"linear": {"activation": None, "weight": None}}
)
```

Or with the CLI:

```bash
vllm serve meta-llama/Llama-3.1-8B --quantization fp8_per_tensor
vllm serve meta-llama/Llama-3.1-8B --quantization fp8_per_block
vllm serve meta-llama/Llama-3.1-8B --quantization mxfp8
vllm serve meta-llama/Llama-3.1-8B --quantization mxfp4

vllm serve Qwen/Qwen3.5-35B-A3B --quantization mxfp4 \
    --quantization-config '{"linear":{"activation":null,"weight":null}}'
```

## Supported Schemes

| Scheme | Weight recipe | Activation recipe | Notes |
| ------ | ------------- | ------------------ | ----- |
| `fp8_per_tensor` | fp8_e4m3 data, fp32 per-tensor scale | fp8_e4m3 data, fp32 per-tensor scale | On some GPUs (Ada, Hopper) linear activations use per-token scaling for better performance |
| `fp8_per_block` | fp8_e4m3 data, fp32 per-128x128-block scale | fp8_e4m3 data, fp32 per-1x128-block scale | |
| `mxfp8` | fp8_e4m3 data, e8m0 per-1x32-block scale | fp8_e4m3 data, e8m0 per-1x32-block scale | Requires SM 100+ (Blackwell or newer) for w8a8, other GPUs use a w8a16 fallback |
| `mxfp4` | fp4_e2m1 data, e8m0 per-1x32-block scale ([OCP MX specs](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)) | - linear: fp4_e2m1 data, e8m0 per-1x32-block scale in some backends, or BF16. <br> - MOE: fp4_e2m1 data, e8m0 per-1x32-block scale. | Linear MXFP4 backend is auto-selected per platform, not enforcing activation dtype. Some use BF16 activation. Use `--linear-backend` to pin one (e.g. `--linear-backend flashinfer`). |

## Advanced Configuration

For fine-grained control, use a `quantization_config` dictionary.

### Schema

```yaml
quantization_config:
  linear:
    weight: <name>      # see QUANT_KEY_NAMES in vllm/config/quantization.py
    activation: <name>
  moe:
    weight: <name>
    activation: <name>
  ignore: [<layer-name-or-regex-or-fnmatch-pattern>, ...]
```

`linear` and `moe` accept a full `{weight, activation}` dict, or a bare
string. A string resolves first against the `--quantization` shorthands
(taking the matching layer-kind slot), then against `QUANT_KEY_NAMES` as a
weight name. Unset fields fall back to the `--quantization` shorthand's
defaults, or for already-quantized checkpoints to whatever the checkpoint
declares.

On XPU, non-block FP8 scaled-mm linear layers default to W8A16; setting `--linear-backend xpu` forces W8A8. Use `--linear-backend xpu_woq` to explicitly select weight-only quantization (W8A16). Setting `--linear-backend torch` also forces W8A8 but runs the GEMM through `torch._scaled_mm` instead of the custom XPU kernel.

The CLI accepts the same shape as JSON or as dotted keys:

```bash
vllm serve <model> --quantization-config '{"moe":{"activation":"mxfp8"}}'
vllm serve <model> --quantization-config.moe.activation mxfp8
```

### Activation overrides on already-quantized checkpoints

For checkpoint-quantized models, `quantization_config` lets you pick an
activation format independently of the baked-in weights. The supported
overrides are checkpoint-specific; today this is wired up for MXFP4 MoE
checkpoints (gpt-oss) where you can opt into FP8 activations:

```bash
vllm serve openai/gpt-oss-20b --quantization-config.moe.activation mxfp8
```

Combine with `--moe-backend` to pin a specific kernel family.

### Re-quantizing layers to a different precision

An online target can re-quantize a checkpoint-quantized (prequantized) layer at load time.

vLLM uses the checkpoint method to load and dequantize the checkpoint weight, and then applies the online quantization method. This requires the checkpoint
method to implement weight dequantization, unsupported source and target
combinations raise an error.

Currently supported combinations are:

| Checkpoint layer | Online target | Requirements |
| ---------------- | ------------- | ------------ |
| Serialized ModelOpt MXFP8 linear | any online linear method | Target-specific hardware requirements |
| Serialized compressed-tensors NVFP4 MoE | any online MoE method | Target-specific hardware requirements |
| Serialized ModelOpt NVFP4 MoE | any online MoE method | Target-specific hardware requirements |
| Serialized Quark NVFP4 MoE | any online MoE method | Target-specific hardware requirements |
| NVFP4 MoE experts of a ModelOpt MXFP8 checkpoint (`moe_quant_algo: NVFP4`, e.g. MiniMax-M3.1) | any online MoE method | Target-specific hardware requirements |

For example, serialized ModelOpt MXFP8 linears can be converted to
per-channel-weight/per-token-activation FP8 at load time:

```bash
vllm serve MiniMaxAI/MiniMax-M3-MXFP8 \
  --linear-backend auto \
  --quantization-config.linear fp8_per_channel
```

Similarly, for example, NVFP4 MoE checkpoints can be re-quantized to any online MoE method,
for example compressed-tensors NVFP4 experts to online MXFP4:

```bash
vllm serve RedHatAI/Qwen3-30B-A3B-NVFP4 \
  --quantization-config '{"targets":{"*mlp.experts*":"mxfp4"}}'
```

!!! info

    Re-quantization is available for both linear and MoE layers.

    Checkpoint-exclusion policy is not enforced by online quantization/re-quantization. Only exclusion through `--quantization-config.targets`/`--quantization-config.ignore` is enforced. 

### MXFP4 with macro block scaling (MoE)

`mxfp4_mbs` is MXFP4 with Macro Block Scaling
([arXiv:2603.08713](https://arxiv.org/abs/2603.08713)). On top of the 1x32 E8M0
block scales, every macro block of consecutive K values in a row carries an
8-bit mantissa factor f = 1 + m/256: the block is multiplied by f before MXFP4
quantization and the GEMM divides it back out. It is an online MoE format (the
per-row variants also for linear layers, see below), run by a Triton W4A4 fused
MoE kernel on gfx950 (MI350/MI355), and is selected through `moe`, `linear` or
`targets` rather than `--quantization`:

| Format | Macro block | Factors on |
| ------ | ----------- | ---------- |
| `mxfp4_mbs` | 128 | activations and weights |
| `mxfp4_mbs256`, `mxfp4_mbs512`, `mxfp4_mbs1024` | 256 / 512 / 1024 | activations and weights |
| `mxfp4_mbs_a`, `mxfp4_mbs<block>_a` | 128 / `<block>` | activations only (weights are plain MXFP4) |
| `mxfp4_mbs_w`, `mxfp4_mbs<block>_w` | 128 / `<block>` | weights only (activations are plain MXFP4) |
| `mxfp4_mbs_row`, `mxfp4_mbs_row_a`, `mxfp4_mbs_row_w` | the whole row | both sides / activations only / weights only |

- Activations take the static factor from their macro block's absolute maximum.
  Weights are quantized once at load time and search
  `VLLM_MXFP4_MBS_WEIGHT_CANDIDATES` factors (default 16) for the smallest
  squared error; per-row factors search them on the `VLLM_MXFP4_MBS_WEIGHT_GRID`
  grid (`octave`, the default, or `linear`: f = 1 + j/16).
- Every macro block costs the GEMM 2 FP32 multiplies per output (1 with
  one-sided factors), so larger macro blocks and one-sided factors are faster.
  Per-row factors are constant along K: the main loop is the plain MXFP4 one and
  only the epilogue applies them.
- Hidden and intermediate sizes must be multiples of the macro block (and of 128).

For example, requantizing the NVFP4 experts of MiniMax-M3.1 (its dense layers
stay MXFP8):

```bash
vllm serve MiniMaxAI/MiniMax-M3.1-Flash --language-model-only \
  --quantization-config '{"moe": "mxfp4_mbs"}'
```

The per-row formats also apply to linear layers (`linear` or `targets`): the
activations are quantized per token with their static factor, the AITER Triton
MXFP4 GEMM runs on the codes and scales, and both factors are divided out of its
FP32 output. Input sizes must be multiples of 128. For example, every decoder
linear layer of a BF16 model in W4A4 (an unquantized checkpoint needs
`--quantization online`):

```bash
vllm serve Qwen/Qwen3-8B --quantization online \
  --quantization-config '{"linear": "mxfp4_mbs_row"}'
```

#### Activation-aware per-row factors (AMS)

With per-row factors (`mxfp4_mbs_row`), each expert weight row's factor can be
chosen by the output error it causes on calibration activations,
`dw(f) H dw(f)^T` with `H = X^T X` over the row's whole input dimension
(AMS, activation-aware macro-scale selection), instead of the row's own squared
error. The format and kernels stay the same; only the factors change. A
calibration run records the experts' inputs on Pile text and saves the factors:

```bash
python examples/features/quantization/mxfp4_ams_calibrate.py \
  --model MiniMaxAI/MiniMax-M3.1-Flash --tensor-parallel-size 4 \
  --language-model-only --out ams_factors
VLLM_MXFP4_AMS_FACTORS=ams_factors vllm serve MiniMaxAI/MiniMax-M3.1-Flash \
  --tensor-parallel-size 4 --language-model-only \
  --quantization-config '{"moe": "mxfp4_mbs_row"}'
```

The factors are per tensor-parallel rank, so serve with the parallel layout the
calibration used. Linear layers in `mxfp4_mbs_row` are calibrated the same way
(each layer accumulates its H during the calibration forward), e.g.
`--quantization online --moe-format none --linear-format mxfp4_mbs_row` for a
dense BF16 model, and loaded with `VLLM_MXFP4_AMS_FACTORS` as above.

### Online quantization on unquantized layers from partially-quantized checkpoints

Online quantization can be used on already quantized checkpoints independently of their original `quant_method` (`modelopt`, `compressed-tensors`, `quark`, etc.), for layers that are left unquantized in the original checkpoint.

The checkpoint `quant_method` remains responsible for its quantized layers, while the selected unquantized layers use the requested online method.

For example:

```bash
vllm serve amd/Qwen3.5-35B-A3B-MXFP4 \
  --quantization-config.linear mxfp8
```

adds MXFP8 quantization to the dense linear layers of a Quark checkpoint where only MOE experts are quantized.

!!! info
    `quantization_config.ignore` is an online-only exclusion: the original `quant_method` relies solely on its own ignore implementation and on the ignored layers specified in `config.json`.

### Separate Schemes for Dense and MoE Layers

You can apply different quantization schemes to dense linear layers and MoE expert layers via the `linear` and `moe` fields. Each accepts either a full spec dict, or a bare string naming an online shorthand (e.g. `"fp8_per_block"`) or weight format (e.g. `"fp8_per_block_static"`); fields not set fall back to the shorthand defaults.

```python
from vllm import LLM

# Linear: per-block FP8; MoE: per-tensor FP8 (inherited from the shorthand)
llm = LLM(
    "ibm-granite/granite-3.0-1b-a400m-base",
    quantization="fp8_per_tensor",
    quantization_config={
        "linear": "fp8_per_block",
    },
)
```

Or,

```python
from vllm import LLM

# Linear: per-tensor FP8 (inherited); MoE: per-block FP8
llm = LLM(
    "ibm-granite/granite-3.0-1b-a400m-base",
    quantization="fp8_per_tensor",
    quantization_config={
        "moe": "fp8_per_block",
    },
)
```

### Excluding Layers from Quantization

Use the `ignore` parameter to skip specific layers. It accepts exact layer names, regex patterns (prefixed with `re:`), and patterns understood by [`fnmatch.fnmatch`](https://docs.python.org/3/library/fnmatch.html#fnmatch.fnmatch):

```python
from vllm import LLM

llm = LLM(
    "ibm-granite/granite-3.0-1b-a400m-base",
    quantization="fp8_per_tensor",
    quantization_config={
        "ignore": [
            # exact layer name
            "model.layers.1.self_attn.o_proj",
            # regex: skip all QKV projections
            "re:.*[qkv]_proj",
            # fnmatch: skip all MoE experts
            "*mlp.experts*",
        ],
    },
)
```

!!! note
    For fused layers (e.g., `qkv_proj` which fuses `q_proj`, `k_proj`, `v_proj`), patterns may match the fused name directly or all of its unfused shard names.

### Fine-Grained Per-Layer Quantization Schemes

Use the `targets` parameter to apply different online shorthands to different layers, instead of one scheme applied everywhere via `linear`/`moe`. Keys are exact layer names, regex patterns (prefixed with `re:`), or patterns understood by [`fnmatch.fnmatch`](https://docs.python.org/3/library/fnmatch.html#fnmatch.fnmatch); values are shorthand names (`fp8_per_tensor`, `fp8_per_block`, `fp8_per_channel`, `mxfp8`, `int8_per_channel_weight_only`, `nvfp4_per_token`).

Example:

```python
from vllm import LLM

llm = LLM(
    "Qwen/Qwen3.5-35B-A3B",
    quantization="online",
    quantization_config={
        "targets": {
            # exact layer name
            "model.layers.0.self_attn.o_proj": "fp8_per_tensor",
            # regex: quantize all QKV projections
            r"re:.*self_attn\.qkv_proj.*": "mxfp8",
            # fnmatch: quantize all MoE experts
            "*mlp.experts*": "mxfp4",
        },
    },
)
```

Or with the CLI:

```bash
vllm serve Qwen/Qwen3.5-35B-A3B \
  --quantization online \
  --quantization-config '{"targets":{"model.layers.0.self_attn.o_proj":"fp8_per_tensor","re:.*self_attn\\.qkv_proj.*":"mxfp8","*mlp.experts*":"mxfp4"}}'
```

!!! info

    - `targets` is mutually exclusive with online `linear` and `moe`: set one or the other, not both.
    - A layer that matches no `targets` pattern is left unchanged from its checkpoint dtype.
    - A layer name may not match both `targets` and `ignore`, raising an error.
    - A layer may not match more than one `targets` pattern, raising an error.
    - fnmatch-style patterns are supported only by online quantization; they are
      not applied to Quark or compressed-tensors configurations.
