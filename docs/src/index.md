```@meta
CurrentModule = HuggingFaceTransformers
```

# HuggingFaceTransformers.jl

Load and run HuggingFace transformer checkpoints in Julia. Weights come from
the Hub in safetensors format or as llama.cpp GGUF files, tokenizers from
`tokenizer.json`, and the forward passes are plain Flux layers, so they
differentiate and move to a GPU like any other Flux model.

The spiritual successor to
[`Transformers.jl`](https://github.com/chengchingwen/Transformers.jl), rebuilt
with a leaner dependency tree and a focus on decoder LLMs.

Every architecture except LLaVA has a numeric-parity test that compares logits
against a reference recorded from `transformers` in Python.

```@docs
HuggingFaceTransformers
load
```

## Installation

Julia 1.10 or newer. Not registered yet, so install from the repository:

```julia
julia> ]
pkg> dev https://github.com/pebeto/HuggingFaceTransformers.jl
```

## Quick start

GPT-2 needs no access token, which makes it the shortest end-to-end example.
Roughly 0.5 GB downloads to `~/.cache/huggingface/hub` on first run.

```julia
using HuggingFaceTransformers
using HuggingFaceTransformers.HFHub: snapshot_download
using HuggingFaceTransformers.Tokenizers: load_tokenizer
using HuggingFaceTransformers.Generation: generate

lm = load("gpt2")
tokenizer = load_tokenizer(snapshot_download("gpt2"))

println(generate(lm, tokenizer, "The Julia language is"; max_new_tokens=32))
```

[`load`](@ref) reads `config.json` to pick the architecture, so no config type is
named and no field is copied by hand. The download is cached, which is why asking
for the snapshot directory a second time costs nothing.

To build a model yourself, for an architecture we do not dispatch on or to change
a hyperparameter, the explicit path is still there:

```julia
using HuggingFaceTransformers.Models:
    GPT2Config, GPT2ForCausalLM, config_from_json, read_config,
    load_weights, load_state_dict!

dir = snapshot_download("gpt2")
cfg = config_from_json(GPT2Config, read_config(dir))
lm = GPT2ForCausalLM(cfg)
load_state_dict!(lm, load_weights(dir))
```

Gated repositories (Llama and Gemma among them) need a token in `HF_TOKEN`, or
a `huggingface-cli login` done once. The package reads the same
`~/.cache/huggingface/token` file the Python library writes.

## Supported architectures

### Decoder language models

| Family | Type | Parity recorded against |
| --- | --- | --- |
| Llama 3.x | [`LlamaForCausalLM`](@ref) | `Llama-3.2-1B/3B-Instruct`, `Llama-3.1-8B/70B-Instruct` |
| Mistral | [`MistralForCausalLM`](@ref) | `Mistral-7B-Instruct-v0.2`, `v0.3` |
| Qwen2 / Qwen2.5 / Qwen3 | [`QwenForCausalLM`](@ref) | `Qwen2.5-0.5B/1.5B/3B/7B-Instruct`, `Qwen3-0.6B` |
| Qwen3.5 (text) | [`Qwen3_5ForCausalLM`](@ref) | `Qwen3.5-0.8B`, `unsloth/Qwen3.8-27B-NVFP4` (four-layer cut) |
| Gemma 2 | [`GemmaForCausalLM`](@ref) | `gemma-2-2b/9b/27b-it` |
| Phi-3 | [`Phi3ForCausalLM`](@ref) | `Phi-3-mini-4k-instruct`, `Phi-3-medium-4k-instruct` |
| GPT-2 | [`GPT2ForCausalLM`](@ref) | `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl` |
| GPT-NeoX / Pythia | [`NeoXForCausalLM`](@ref) | `pythia-70m/410m/1b/6.9b` |
| Mixtral (sparse MoE) | [`MixtralForCausalLM`](@ref) | `Mixtral-8x7B/8x22B-Instruct-v0.1` |
| gpt-oss | [`GptOssForCausalLM`](@ref) | `gpt-oss-20b` (two-layer cut, float32) |

Llama 3 RoPE scaling, Mistral and Gemma sliding-window attention, Gemma's logit
softcapping, Qwen3's per-head query and key norms, Phi-3's fused QKV, NeoX's
partial RoPE and parallel-residual block, Mixtral's top-k expert routing,
gpt-oss's attention sinks, YaRN RoPE and MXFP4 experts, and Qwen3.5's Gated
DeltaNet linear attention ([`Layers.GatedDeltaNet`](@ref)) are all handled inside
these types. gpt-oss keeps its experts packed and memory-mapped, so the 20B model
runs in about 20 GB; see [Memory notes](@ref).

GGUF files with the `llama` (Llama 2 and 3.x, Mistral, SmolLM, TinyLlama),
`qwen2`, `qwen3` and `gemma2` architectures load as these same model types,
together with the tokenizer, chat template and stop tokens the file carries; see
[GGUF files](guide/loading.md#GGUF-files).

### Encoders and embeddings

| Family | Type | Parity recorded against |
| --- | --- | --- |
| BERT / RoBERTa | [`BertModel`](@ref), [`BertForMaskedLM`](@ref) | `bert-base-uncased`, `bert-base-cased`, `roberta-base`, `roberta-large` |
| Sentence embeddings | [`BertEmbeddingModel`](@ref) | `bge-small-en-v1.5`, `e5-small-v2` |
| Nomic | [`NomicBertModel`](@ref) | `nomic-embed-text-v1.5` |

### Vision, audio, and multimodal

| Family | Type | Parity recorded against |
| --- | --- | --- |
| ViT | [`ViTModel`](@ref), [`ViTForImageClassification`](@ref) | `vit-base-patch16-224` |
| SigLIP | [`SiglipModel`](@ref) | `siglip-base-patch16-224` |
| DINOv2 | [`Dinov2Model`](@ref) | `facebook/dinov2-base` |
| Whisper | [`WhisperModel`](@ref), [`transcribe`](@ref) | `openai/whisper-base` |
| LLaVA | [`LlavaForConditionalGeneration`](@ref) | unit tests only, no recorded fixture |

## Rough edges

- [`load`](@ref) dispatches on the architectures listed in
  [`Models.AUTO_ARCHITECTURES`](@ref). Anything else needs the config built by
  hand, and checkpoints we cannot represent faithfully are refused rather than
  approximated: Phi-3's longrope variants and DINOv2-giant's SwiGLU FFN both
  throw.
- There is no continuous batching; a batch runs until its last row finishes.
- Image files are decoded by FileIO, JpegTurbo, or Images.jl rather than this
  package; [`Models.ImageProcessor`](@ref) takes over from the decoded image.
  Only the ViT, SigLIP, Bit (DINOv2), and CLIP processors are implemented.
- Whisper's [`transcribe`](@ref) recomputes the decoder each step rather than
  using a KV cache, making cost quadratic in output length. Audio decoding is not
  in the package: pass 16 kHz mono samples to
  [`Models.WhisperFeatureExtractor`](@ref).
- LLaVA expects a vision tower that returns patch features with the CLS token
  already dropped. SigLIP fits; a CLIP tower is not implemented, which is what
  llava-1.5 end-to-end parity is waiting on.
- gpt-oss decodes its MXFP4 experts on the CPU only, and GGUF weights stay
  packed only on the CPU; load with `packed=false` for a GPU.
- Qwen3.5 loads the language model only (no vision tower), runs its delta-net
  layers and packed FP8/NVFP4 weights on the CPU, and cannot be used for
  speculative decoding, whose cache rewind its recurrent state does not allow.
- Mixtral runs each expert once over its assigned tokens without fusing the
  expert matmuls.

## License

MIT.
