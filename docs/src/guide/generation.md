```@meta
CurrentModule = HuggingFaceTransformers
```

# Generation

[`Generation.generate`](@ref) mirrors the keyword arguments of HuggingFace's
`model.generate`. Token IDs are 0-indexed to match HF, and the return value is
the full `[prompt..., generated...]` sequence. A vector of prompts generates as
one batch, as covered under Batches below.

```julia
ids = generate(
    lm,
    prompt_ids;
    max_new_tokens=256,
    do_sample=true,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.1,
    eos_token_id=[128001, 128009],
)
```

Greedy decoding is the default. Passing `do_sample=false` ignores
`temperature`, `top_k`, `top_p`, and `rng` entirely. The repetition penalty
follows the HF rule: logits at already-seen IDs are divided when the penalty is
positive and multiplied when it is negative.

There is a two-argument form that tokenizes and detokenizes around the call,
which is the one to reach for in a REPL:

```julia
reply = generate(lm, tokenizer, "Explain why grass is green."; max_new_tokens=64)
```

## Checkpoint defaults

Most checkpoints ship a `generation_config.json` with their stop tokens and
recommended sampling settings. [`Generation.load_generation_config`](@ref) reads it
into a [`Generation.GenerationConfig`](@ref), and `generate` takes its defaults
from that. Keywords you pass still win:

```julia
gen = load_generation_config(dir)
ids = generate(lm, prompt_ids; generation_config=gen, max_new_tokens=256)
```

Unset fields take `transformers`' defaults, so a config that turns on
`do_sample` without naming `top_k` samples with `top_k=50`, as HF does. A
checkpoint without the file gets its token ids from `config.json`. The one
difference from HF is the length: when the file sets neither `max_new_tokens` nor
`max_length`, `generate` adds its usual 16 tokens rather than capping the whole
sequence at 20.

## Streaming

[`Generation.TextStreamer`](@ref) prints text as it is generated, in the same way
`transformers.TextStreamer` does:

```julia
generate(lm, prompt_ids; max_new_tokens=256, streamer=TextStreamer(tokenizer; skip_prompt=true))
```

Each piece is printed once its characters are complete. A character split across
tokens, which byte-level BPE and SentencePiece byte fallback both produce, arrives
whole. A few tokens of context are decoded ahead of each piece, which keeps the
space a SentencePiece decoder strips from the start of a string. Pass a function
instead of an `IO` to receive the pieces yourself.

Any callable works as `streamer`. It is called once with the prompt ids, then with
each new token as a one-element vector, the way HF calls `streamer.put`. Returning
`false` from a token call stops generation after that token. Streaming takes a
single prompt, not a batch.

## Stop strings

`stop_strings` ends generation when the decoded text produces one of the strings,
which needs the tokenizer:

```julia
ids = generate(lm, prompt_ids; stop_strings=["</tool_call>", "\nUser:"], tokenizer=tokenizer)
```

The form that takes a tokenizer passes it on by itself. Matching follows HF's
`StopStringCriteria`: a stop string counts when it overlaps the newest token,
including when that token runs past its end, and it stays in the output. Batched
generation stops each row on its own.

## Driving the KV-cache yourself

[`Layers.KVCache`](@ref) is preallocated as
`(head_dim, n_kv_heads, max_seq, batch)` and mutated in place. The feature-first
layout means cache writes are zero-copy slice assignments rather than
`permutedims` round trips.

`generate` allocates and manages the cache for you. Call the model directly when
you want the logits:

```julia
caches = build_caches(lm, max_seq, 1)

logits = lm(reshape(prompt_ids, :, 1); caches=caches, step=1)   # prefill
next = lm(reshape([token], 1, 1); caches=caches, step=length(prompt_ids) + 1)

reset!(caches)   # zero the cache to reuse it for another sequence
```

[`Models.build_caches`](@ref) has a method per architecture, so the cache is
sized from that model's head count and head dimension.

## Batches

Prompts of differing length generate together by passing a vector of them:

```julia
outs = generate(lm, [[3, 7, 11], [9, 2]]; max_new_tokens=32)   # one row per prompt
texts = generate(lm, tokenizer, ["The capital of France is", "Julia is"])
```

Prompts are padded on the left so every row's last prompt token lands in the same
column, which lets one shared decode step advance all rows. Attention orders by
the padded indices, which is exact for rotary models: RoPE scores depend on the
difference between query and key positions, so a per-row offset cancels. GPT-2's
positions are learned embeddings, where an offset would change the vector rather
than cancel, so its trunk counts each row's real tokens from the mask instead.
Greedy decoding reproduces the single-prompt path token for token for every
supported decoder.

Each row stops at its own EOS while the others continue.

With `do_sample`, draws are taken per row from the shared `rng`, so the stream
differs from running each prompt separately even though the distribution matches.

## Speech

Whisper goes from raw audio to text with a feature extractor in front:

```julia
using HuggingFaceTransformers
using HuggingFaceTransformers.HFHub: snapshot_download
using HuggingFaceTransformers.Tokenizers: load_tokenizer, decode
using HuggingFaceTransformers.Models: load_feature_extractor, transcribe

dir = snapshot_download("openai/whisper-base")
model, tokenizer = load(dir), load_tokenizer(dir)
fe = load_feature_extractor(dir)

features = reshape(fe(samples), 80, 3000, 1)   # samples: 16 kHz mono
prompt = [50258, 50259, 50359, 50363]           # SOT, English, transcribe, no timestamps
ids = transcribe(model, features, prompt)
println(decode(tokenizer, ids[(length(prompt) + 1):end]; skip_special_tokens=true))
```

[`Models.WhisperFeatureExtractor`](@ref) reproduces HF's pipeline: a centred STFT
under a periodic Hann window, a Slaney mel projection, `log10`, and Whisper's
clamp and rescale. On a LibriSpeech sample this transcribes token for token what
HF does. Audio is padded or truncated to 30 s. Decoding audio files is not in the
package, so read them with a library of your choice and resample to 16 kHz.

## Chat templates

[`Generation.ChatTemplate`](@ref) renders a model's chat template through a small
Jinja2 interpreter that follows HF's Jinja environment, and
[`Generation.load_chat_template`](@ref) finds the template where HF does
(`chat_template.jinja`, else `tokenizer_config.json`). The Qwen3, Qwen2.5,
Qwen3.5 and gpt-oss templates are checked against `apply_chat_template` and
render byte for byte, tools, thinking blocks, Qwen3.5's image placeholders and
gpt-oss's TypeScript tool schemas included; inputs a template rejects in HF are
rejected here too.
Keyword arguments become template variables, so `enable_thinking=false` turns off
Qwen3's thinking and `reasoning_effort="low"` shortens gpt-oss's.

```julia
template = load_chat_template(dir)

prompt = template(
    [
        Dict("role" => "system", "content" => "You are a terse assistant."),
        Dict("role" => "user", "content" => "What is the capital of Peru?"),
    ];
    add_generation_prompt=true,
    bos_token="<|begin_of_text|>",
)
```

The interpreter covers what these templates use: conditionals, loops with
`break`, `continue` and unpacking, `set` and `namespace()`, macros, Python
indexing and slicing, inline `if`, list literals, the common tests and filters,
string and dict methods, and `strftime_now`; the [`Generation.ChatTemplate`](@ref)
docstring has the full list. As in HF, `trim_blocks` and `lstrip_blocks` are on,
and `tojson` writes what Python's `json.dumps` does (`{"a": 1}`, with spaces).

gpt-oss answers in harmony format: its reasoning in an `analysis` channel, then
the answer in a `final` one, ended by `<|return|>`. Its `generation_config.json`
holds the stop tokens, so generate with it and keep the final channel:

```julia
template = load_chat_template(dir)
messages = [Dict("role" => "user", "content" => "What is the capital of Peru?")]
prompt = encode(tokenizer, template(messages; reasoning_effort="low"))
out = generate(lm, prompt; generation_config=load_generation_config(dir), max_new_tokens=256)
text = decode(tokenizer, out[(length(prompt) + 1):end]; skip_special_tokens=false)
answer = match(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)"s, text)[1]
```

Undefined names and missing members follow Jinja: they are falsy in a test and
render as empty, rather than raising. That is what lets the tool-capable
templates the modern instruct models ship (Qwen, Llama 3.1+, Mistral v0.3) render
for ordinary chat, since their `{% if tools %}` sections are simply skipped when
you pass no tools. When you do pass `tools`, schemas, tool calls and tool
responses render as HF renders them. Turning the model's tool-call output back
into a call is up to you. Reaching *through*
an undefined value (`missing.attr`) does raise, because that is a template bug
rather than a branch to skip, and an undefined value is distinct from `none`: a
variable explicitly set to `none` is still defined.

A template that reaches for something unsupported (dict literals, `{% call %}`
blocks, includes) raises, which is why the examples carry a plain fallback
template and warn when they fall back to it.

[`Generation.apply_chat_template`](@ref) is the one-shot form when you don't
need to keep the parsed template around.

## Speculative decoding

```julia
ids = speculative_generate(target, draft, prompt_ids; n_draft=4, max_new_tokens=64)
```

The small `draft` model proposes `n_draft` tokens autoregressively, the large
`target` verifies them in a single forward pass, and the accept/reject rule
keeps the output distributed exactly as `target` alone would produce it. Greedy
speculative decoding reproduces `generate(target, ...)` byte for byte, which is
what the test suite asserts.

The two models must share a vocabulary, since token IDs are compared directly;
a mismatched LM-head width raises an error. `top_k`, `top_p`, and
`repetition_penalty` are not applied on this path yet.

Speedup tracks the draft's acceptance rate, because the win is verifying
`n_draft` tokens per target forward instead of one. Each round also sync-feeds
the last committed token to both models before drafting, and that single-token
pass is overhead a tuned implementation would fold into the next verify pass.

## Multimodal generation

[`Models.generate_multimodal`](@ref) runs the LLaVA path: image features are
projected and spliced into the text embeddings at the image-token positions,
then the language model generates over the merged sequence. Use
[`Models.forward_from_features`](@ref) when you have already computed the vision
features and only want logits.
