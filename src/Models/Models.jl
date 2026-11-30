"""
    HuggingFaceTransformers.Models

Concrete model architectures (`LlamaForCausalLM`, `BertModel`, ...) plus the
state-dict mapping tables that translate HuggingFace parameter keys
(`model.layers.0.self_attn.q_proj.weight`) into Julia layer addresses.
A new model adds a config struct, its layer wiring and a state-dict map, plus
the parity test and example `CONTRIBUTING.md` asks for.
"""
module Models

using Flux
using Functors
using JSON3
using Mmap: Mmap
using BFloat16s: BFloat16
using SafeTensors: load_safetensors, load_sharded_safetensors
using ..Layers:
    RMSNorm,
    GemmaRMSNorm,
    LayerNorm,
    RoPE,
    YarnRopeScaling,
    Linear,
    SiLUGatedMLP,
    GeluGatedMLP,
    GeluMLP,
    MoEMLP,
    GQA,
    GatedDeltaNet,
    DeltaNetCache,
    sdpa,
    QuantizedInt8Matrix,
    KVCache,
    _gelu_exact
using ..Tokenizers: Tokenizer, encode
using ..GGUF: GGUF

export load_weights, load_into!
export TokenEmbedding, DecoderLayer, DecoderModel, build_caches, load_state_dict!
export LlamaConfig, LlamaRopeScaling, LlamaForCausalLM, llama_state_dict_map
export MistralConfig, MistralForCausalLM, mistral_state_dict_map
export QwenConfig, QwenForCausalLM, qwen_state_dict_map
export Qwen3_5Config, Qwen3_5ForCausalLM, qwen3_5_state_dict_map
export GemmaConfig, GemmaDecoderLayer, GemmaModel, GemmaForCausalLM, gemma_state_dict_map
export Phi3Config, Phi3ForCausalLM, phi3_state_dict_map
export GPT2Config, GPT2Model, GPT2ForCausalLM, gpt2_state_dict_map
export NeoXConfig, NeoXDecoderLayer, NeoXForCausalLM, neox_state_dict_map
export BertConfig,
    BertEmbeddings,
    BertEncoderLayer,
    BertEncoder,
    BertModel,
    BertLMHead,
    BertForMaskedLM,
    bert_state_dict_map
export BertEmbeddingModel, embed, mean_pool, cls_pool, l2_normalize
export NomicBertConfig, NomicBertModel, nomic_state_dict_map
export ViTConfig, ViTModel, ViTForImageClassification, vit_state_dict_map
export SiglipConfig, SiglipVisionConfig, SiglipTextConfig
export SiglipVisionModel, SiglipTextModel, SiglipModel, siglip_state_dict_map
export Dinov2Config, Dinov2Model, dinov2_state_dict_map
export WhisperConfig, WhisperModel, whisper_state_dict_map, transcribe
export WhisperFeatureExtractor, mel_filter_bank, load_feature_extractor
export ImageProcessor, load_image_processor
export LlavaForConditionalGeneration, LlavaMultiModalProjector, llava_state_dict_map
export forward_from_features, generate_multimodal, forward_embeds
export LoRALinear, LoraConfig, lora_wrap, merge_lora, lora_scaling
export save_lora, load_lora, apply_lora!
export MixtralConfig, MixtralForCausalLM, mixtral_state_dict_map
export GptOssConfig, GptOssForCausalLM, GptOssMLP, GptOssExperts, MXFP4Weights
export gpt_oss_state_dict_map, decode_mxfp4!, mxfp4_mul!
export Float8E4M3, FP8Matrix, NVFP4Matrix, BF16Matrix
export convert_eltype, fp16, bf16, fp32
export QuantizedInt8Matrix, quantize_int8
export read_config, config_from_json, load_pretrained, AUTO_ARCHITECTURES
export GGUFWeights, GGUFMatrix, GGUFEmbedding, load_gguf_model

include("float8.jl")
include("weights.jl")
include("state_dict.jl")
include("decoder.jl")
include("llama.jl")
include("mistral.jl")
include("qwen.jl")
include("qwen3_5.jl")
include("gemma.jl")
include("phi3.jl")
include("gpt2.jl")
include("neox.jl")
include("bert.jl")
include("embedding.jl")
include("nomic.jl")
include("vit.jl")
include("siglip.jl")
include("dinov2.jl")
include("whisper.jl")
include("whisper_features.jl")
include("image_processor.jl")
include("llava.jl")
include("lora.jl")
include("mixtral.jl")
include("gpt_oss.jl")
include("packed_weights.jl")
include("dtype.jl")
include("quantize.jl")
# Last: the dispatch table references every config and wrapper type above.
include("auto.jl")
include("gguf.jl")

end # module Models
