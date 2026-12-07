"""
    HuggingFaceTransformers.Tokenizers

Generic tokenizers driven by HuggingFace's `tokenizer.json` schema, covering
BPE (byte-level or with byte fallback), SentencePiece Unigram, and WordPiece. The
tokenizer a GGUF file carries loads too. There are no per-model tokenizer
subclasses: [`load_tokenizer`](@ref) is the single public entry point
for the vast majority of models.
"""
module Tokenizers

using Base64: base64decode
using JSON3
using ..GGUF: GGUF

export Tokenizer, AddedToken, load_tokenizer, load_wordpiece_from_vocab_txt, encode, decode
export encode_batch, pad_token_id

include("byte_level.jl")
include("bpe.jl")
include("unigram.jl")
include("wordpiece.jl")
include("normalizer.jl")
include("pretokenizer.jl")

"""
    AddedToken

An entry from a tokenizer's `added_tokens` table: the literal `content` string,
the `id` it maps to, and whether it is a `special` token. Added tokens are
matched before the model's own segmentation runs, and
[`decode`](@ref) can skip the special ones.

`lstrip` and `rstrip` say whether the token absorbs adjacent whitespace.
RoBERTa's `<mask>` sets `lstrip`, so "is <mask>." encodes without a separate
space token before the mask; ignoring the flag leaves a stray `Ġ` behind and
shifts every following position.
"""
struct AddedToken
    id::Int
    content::String
    special::Bool
    lstrip::Bool
    rstrip::Bool
end

# Most added tokens strip nothing; RoBERTa's `<mask>` is the common exception.
function AddedToken(id::Integer, content::AbstractString, special::Bool)
    return AddedToken(Int(id), String(content), special, false, false)
end

"""
    PostProcessor

The special tokens a checkpoint wraps around an encoded sequence, read from
`tokenizer.json`'s `post_processor`. Every processor in the wild that touches
token ids does so as a prefix and a suffix around the sequence: `[CLS] A [SEP]`
for BERT, `<s> A </s>` for RoBERTa, `A </s>` for SigLIP, and
`<|startoftranscript|> <|notimestamps|> A <|endoftext|>` for Whisper. Offset-only
processors such as `ByteLevel` add nothing, so both vectors are empty.

Pair encoding (`[CLS] A [SEP] B [SEP]`) is not represented yet; only the single
sequence form is.
"""
struct PostProcessor
    prefix_ids::Vector{Int}
    suffix_ids::Vector{Int}
end

PostProcessor() = PostProcessor(Int[], Int[])

_adds_special_tokens(p::PostProcessor) = !isempty(p.prefix_ids) || !isempty(p.suffix_ids)

# `TemplateProcessing` names its specials indirectly: `single` lists entries and
# `special_tokens` maps each name to the ids it expands to.
function _template_ids(entries, specials)
    prefix, suffix, seen_sequence = Int[], Int[], false
    for entry in entries
        obj = entry::JSON3.Object
        if haskey(obj, :Sequence)
            seen_sequence = true
        elseif haskey(obj, :SpecialToken)
            name = String(obj[:SpecialToken][:id])
            haskey(specials, Symbol(name)) || throw(
                ArgumentError("post_processor references unknown special token `$(name)`"),
            )
            ids = Int[Int(i) for i in specials[Symbol(name)][:ids]]
            append!(seen_sequence ? suffix : prefix, ids)
        else
            throw(ArgumentError("unrecognized post_processor entry: $(collect(keys(obj)))"))
        end
    end
    return PostProcessor(prefix, suffix)
end

# Offset-only processors leave ids untouched.
const _OFFSET_ONLY_PROCESSORS = ("ByteLevel", "Metaspace")

function _parse_post_processor(raw::JSON3.Object)
    typ = String(raw[:type])

    if typ in _OFFSET_ONLY_PROCESSORS
        return PostProcessor()
    elseif typ == "TemplateProcessing"
        return _template_ids(
            get(raw, :single, ()), get(raw, :special_tokens, JSON3.Object())
        )
    elseif typ in ("RobertaProcessing", "BertProcessing")
        # Both state their tokens directly as [token, id] pairs.
        cls = raw[:cls]
        sep = raw[:sep]
        return PostProcessor(Int[Int(cls[2])], Int[Int(sep[2])])
    elseif typ == "Sequence"
        combined = PostProcessor()
        for inner in get(raw, :processors, ())
            part = _parse_post_processor(inner::JSON3.Object)
            combined = PostProcessor(
                vcat(combined.prefix_ids, part.prefix_ids),
                vcat(part.suffix_ids, combined.suffix_ids),
            )
        end
        return combined
    end

    # Silently dropping special tokens would produce plausible-looking but wrong
    # prompts, so refuse instead.
    throw(ArgumentError("unsupported post_processor type: $(typ)"))
end

"""
    Tokenizer{M}

A loaded HuggingFace tokenizer. `M` is the segmentation model: `BPEModel`
(GPT-2, Llama, Mistral, Qwen, Phi-3, Gemma, NeoX, RoBERTa, and every GGUF
tokenizer), `UnigramModel` (SentencePiece unigram checkpoints such as T5, XLM-R
and SigLIP), or `WordPieceModel` (BERT and its descendants).
"""
struct Tokenizer{M}
    model::M
    normalizer::Normalizer
    pre_tokenizer::PreTokenizer
    decoder::Decoder
    added_tokens::Vector{AddedToken}
    added_token_lookup::Dict{String,Int}
    id_lookup::Dict{Int,String}
    post_processor::PostProcessor
end

# Checkpoints predating the post-processor field, and the vocab.txt path, add
# nothing around the sequence.
function Tokenizer(
    model, normalizer, pre_tokenizer, decoder, added, added_lookup, id_lookup
)
    return Tokenizer(
        model,
        normalizer,
        pre_tokenizer,
        decoder,
        added,
        added_lookup,
        id_lookup,
        PostProcessor(),
    )
end

function _parse_merges(raw::AbstractVector)
    out = Tuple{String,String}[]
    for entry in raw
        if entry isa AbstractString
            i = findfirst(' ', entry)
            i === nothing && throw(ArgumentError("malformed BPE merge: $(entry)"))
            push!(out, (entry[1:prevind(entry, i)], entry[nextind(entry, i):end]))
        elseif entry isa AbstractVector && length(entry) == 2
            a, b = entry[1], entry[2]
            (a isa AbstractString && b isa AbstractString) ||
                throw(ArgumentError("BPE merge entries must be strings: $(entry)"))
            push!(out, (String(a), String(b)))
        else
            throw(ArgumentError("unrecognized BPE merge entry: $(entry)"))
        end
    end
    return out
end

# `type` was added to `tokenizer.json` after the first checkpoints shipped, and
# files without it are still on the Hub (`gpt2`'s among them). HF infers the model
# from which fields are present, so do the same: a `merges` list means BPE, a
# vocab of `[token, score]` pairs means Unigram, and a plain vocab object without
# merges means WordPiece.
function _infer_model_type(m::JSON3.Object)
    haskey(m, :merges) && return "BPE"
    vocab = get(m, :vocab, nothing)
    vocab isa JSON3.Array && return "Unigram"
    vocab isa JSON3.Object && return "WordPiece"
    throw(
        ArgumentError(
            "tokenizer.json `model` has no `type` and no recognizable vocab to " *
            "infer one from; keys present: $(collect(keys(m)))",
        ),
    )
end

function _parse_model(m::JSON3.Object)
    typ = haskey(m, :type) ? String(m[:type]::AbstractString) : _infer_model_type(m)
    if typ == "BPE"
        vocab_raw = m[:vocab]::JSON3.Object
        vocab = Dict{String,Int}()
        for (k, v) in pairs(vocab_raw)
            vocab[String(k)] = Int(v::Integer)
        end
        merges = _parse_merges(m[:merges]::JSON3.Array)
        unk_raw = get(m, :unk_token, nothing)
        unk = unk_raw isa AbstractString ? String(unk_raw) : nothing
        return BPEModel(
            vocab,
            merges,
            unk;
            byte_fallback=_json_bool(m, :byte_fallback, false),
            ignore_merges=_json_bool(m, :ignore_merges, false),
        )
    elseif typ == "Unigram"
        vocab_raw = m[:vocab]::JSON3.Array
        vocab = Tuple{String,Float64}[]
        for entry in vocab_raw
            arr = entry::JSON3.Array
            length(arr) == 2 ||
                throw(ArgumentError("Unigram vocab entry must be [token, score]: $(arr)"))
            push!(vocab, (String(arr[1]::AbstractString), Float64(arr[2]::Real)))
        end
        unk_id_raw = get(m, :unk_id, nothing)
        unk_id = unk_id_raw isa Integer ? Int(unk_id_raw) : nothing
        byte_fallback = Bool(get(m, :byte_fallback, false)::Bool)
        return UnigramModel(vocab; unk_id=unk_id, byte_fallback=byte_fallback)
    elseif typ == "WordPiece"
        vocab_raw = m[:vocab]::JSON3.Object
        vocab = Dict{String,Int}()
        for (k, v) in pairs(vocab_raw)
            vocab[String(k)] = Int(v::Integer)
        end
        unk = String(get(m, :unk_token, "[UNK]")::AbstractString)
        prefix = String(get(m, :continuing_subword_prefix, "##")::AbstractString)
        max_chars = Int(get(m, :max_input_chars_per_word, 100)::Integer)
        return WordPieceModel(
            vocab;
            unk_token=unk,
            continuing_subword_prefix=prefix,
            max_input_chars_per_word=max_chars,
        )
    else
        throw(
            ArgumentError(
                "unsupported tokenizer model: $(typ); supported: BPE, Unigram, WordPiece"
            ),
        )
    end
end

# A key can be absent or explicitly null; `bert-base-uncased` ships
# `"strip_accents": null`. Both mean "unset".
function _json_bool(obj, key::Symbol, default::Bool)
    haskey(obj, key) || return default
    value = obj[key]
    return isnothing(value) ? default : Bool(value)
end

function _parse_normalizer(n::Union{Nothing,JSON3.Object})
    n === nothing && return IdentityNormalizer()
    typ = String(n[:type]::AbstractString)
    if typ == "BertNormalizer"
        # Named `lower` rather than `lowercase` so it does not shadow
        # `Base.lowercase` for the rest of this function.
        lower = _json_bool(n, :lowercase, true)
        # An unset `strip_accents` follows `lowercase`, which is what HF does.
        # Defaulting it to `true` instead would strip accents on cased
        # checkpoints and silently diverge from the reference tokenization.
        strip_accents = _json_bool(n, :strip_accents, lower)
        return BertNormalizer(;
            clean_text=_json_bool(n, :clean_text, true),
            handle_chinese_chars=_json_bool(n, :handle_chinese_chars, true),
            strip_accents=strip_accents,
            lowercase=lower,
        )
    elseif typ == "Sequence"
        # A pipeline, applied in order. SentencePiece checkpoints express their
        # word-boundary convention this way (prepend `▁`, then space -> `▁`), so
        # picking one child and dropping the rest silently mis-segments everything.
        children = n[:normalizers]::JSON3.Array
        return SequenceNormalizer(
            Normalizer[_parse_normalizer(c::JSON3.Object) for c in children]
        )
    elseif typ == "Prepend"
        return PrependNormalizer(String(n[:prepend]::AbstractString))
    elseif typ == "Replace"
        return ReplaceNormalizer(
            _parse_pattern(n[:pattern]), String(n[:content]::AbstractString)
        )
    elseif typ in ("NFC", "NFD", "NFKC", "NFKD")
        return UnicodeNormalizer(Symbol(typ))  # Unicode.normalize wants :NFC, not :nfc
    elseif typ == "Lowercase"
        return LowercaseNormalizer()
    elseif typ == "Strip"
        return StripNormalizer(
            _json_bool(n, :strip_left, true), _json_bool(n, :strip_right, true)
        )
    elseif typ == "StripAccents"
        return StripAccentsNormalizer()
    elseif typ == "Nmt"
        return NmtNormalizer()
    elseif typ == "Precompiled"
        charsmap = get(n, :precompiled_charsmap, nothing)
        # An empty map normalizes nothing, which is how HF reads it too.
        charsmap isa AbstractString && !isempty(charsmap) || return IdentityNormalizer()
        return PrecompiledNormalizer(base64decode(charsmap))
    end

    # Falling back to identity here would silently change the tokenization.
    throw(ArgumentError("unsupported normalizer type: $(typ)"))
end

const _SPLIT_BEHAVIORS = Dict(
    "Isolated" => :isolated,
    "Removed" => :removed,
    "MergedWithPrevious" => :merged_with_previous,
    "MergedWithNext" => :merged_with_next,
    "Contiguous" => :contiguous,
)

# A `tokenizer.json` pattern: {"String": "..."} is literal, {"Regex": "..."} a regex.
function _parse_pattern(pattern)
    haskey(pattern, :String) && return String(pattern[:String]::AbstractString)
    haskey(pattern, :Regex) && return Regex(String(pattern[:Regex]::AbstractString))
    throw(ArgumentError("unknown pattern $(pattern)"))
end

function _parse_pre_tokenizer(p::JSON3.Object)
    typ = String(p[:type]::AbstractString)
    if typ == "Sequence"
        children = p[:pretokenizers]::JSON3.Array
        steps = PreTokenizer[]
        for child in children
            push!(steps, _parse_pre_tokenizer(child::JSON3.Object))
        end
        return SequencePreTokenizer(steps)
    elseif typ == "ByteLevel"
        return ByteLevelPreTokenizer(
            Bool(get(p, :add_prefix_space, false)::Bool),
            Bool(get(p, :use_regex, true)::Bool),
        )
    elseif typ == "Split"
        pattern = _parse_pattern(p[:pattern])
        regex = pattern isa Regex ? pattern : _literal_regex(pattern)
        behavior = get(_SPLIT_BEHAVIORS, String(p[:behavior]::AbstractString), nothing)
        isnothing(behavior) && throw(
            ArgumentError("Split pretokenizer with unsupported behavior: $(p[:behavior])"),
        )
        return SplitPreTokenizer(regex, behavior, _json_bool(p, :invert, false))
    elseif typ == "WhitespaceSplit"
        return WhitespaceSplitPreTokenizer()
    elseif typ == "Whitespace"
        return SplitPreTokenizer(r"\w+|[^\w\s]+", :removed, true)
    elseif typ == "Metaspace"
        replacement = String(get(p, :replacement, "▁")::AbstractString)
        scheme_raw = get(p, :prepend_scheme, "always")
        # HF tokenizers historically also used the bool flag `add_prefix_space`;
        # honor either form.
        scheme = if scheme_raw isa AbstractString
            s = String(scheme_raw)
            if s == "always"
                :always
            elseif s == "first"
                :first
            elseif s == "never"
                :never
            else
                throw(ArgumentError("unknown Metaspace prepend_scheme: $(s)"))
            end
        else
            Bool(get(p, :add_prefix_space, true)::Bool) ? :always : :never
        end
        return MetaspacePreTokenizer(replacement, scheme, _json_bool(p, :split, true))
    elseif typ == "BertPreTokenizer"
        return BertPreTokenizer()
    elseif typ == "Digits"
        # Numbers split from the text around them, digit by digit or as runs.
        individual = _json_bool(p, :individual_digits, false)
        return SplitPreTokenizer(individual ? r"\p{N}" : r"\p{N}+", :isolated)
    else
        throw(ArgumentError("unsupported pre_tokenizer type: $(typ)"))
    end
end

function _parse_decoder(d::JSON3.Object)
    typ = String(d[:type]::AbstractString)
    if typ == "ByteLevel"
        return ByteLevelDecoder()
    elseif typ == "Sequence"
        children = d[:decoders]::JSON3.Array
        steps = Decoder[]
        for child in children
            push!(steps, _parse_decoder(child::JSON3.Object))
        end
        return SequenceDecoder(steps)
    elseif typ == "Replace"
        pat = d[:pattern]::JSON3.Object
        haskey(pat, :String) ||
            throw(ArgumentError("Replace decoder only supports literal-string patterns"))
        return ReplaceDecoder(
            String(pat[:String]::AbstractString), String(d[:content]::AbstractString)
        )
    elseif typ == "ByteFallback"
        return ByteFallbackDecoder()
    elseif typ == "Fuse"
        return FuseDecoder()
    elseif typ == "Strip"
        return StripDecoder(
            String(d[:content]::AbstractString),
            Int(get(d, :start, 0)::Integer),
            Int(get(d, :stop, 0)::Integer),
        )
    elseif typ == "Metaspace"
        replacement = String(get(d, :replacement, "▁")::AbstractString)
        scheme = get(d, :prepend_scheme, nothing)
        strip_first = if scheme isa AbstractString
            scheme != "never"
        else
            _json_bool(d, :add_prefix_space, true)
        end
        return MetaspaceDecoder(replacement, strip_first)
    elseif typ == "WordPiece"
        return WordPieceDecoder(
            String(get(d, :prefix, "##")::AbstractString),
            Bool(get(d, :cleanup, true)::Bool),
        )
    else
        throw(ArgumentError("unsupported decoder type: $(typ)"))
    end
end

"""
    load_tokenizer(path) -> Tokenizer

Load a HuggingFace `tokenizer.json`. `path` may be the JSON file itself or
a directory containing one.

Supported:

- BPE, byte-level for the GPT-2, Llama 3, Qwen and RoBERTa family, or with
  byte fallback for Llama 2, Mistral, Phi-3 and Gemma.
- Unigram, for SentencePiece unigram checkpoints such as T5, XLM-R, ALBERT and
  SigLIP, including their precompiled normalization rules.
- WordPiece with `BertNormalizer`, for BERT and its descendants.

Checkpoints that ship only a `vocab.txt` load through
[`load_wordpiece_from_vocab_txt`](@ref) instead.

A path ending in `.gguf` reads the tokenizer a llama.cpp file carries in its
metadata instead; see the GGUF section of the loading guide for what is covered.
"""
function load_tokenizer(path::AbstractString)
    isfile(path) && endswith(path, ".gguf") && return _gguf_tokenizer(path)
    file = isdir(path) ? joinpath(path, "tokenizer.json") : path
    isfile(file) || throw(ArgumentError("tokenizer.json not found at $(file)"))

    parsed = JSON3.read(read(file, String))::JSON3.Object

    model = _parse_model(parsed[:model]::JSON3.Object)

    norm_raw = get(parsed, :normalizer, nothing)
    norm = norm_raw isa JSON3.Object ? _parse_normalizer(norm_raw) : IdentityNormalizer()

    pre_raw = get(parsed, :pre_tokenizer, nothing)
    pre = pre_raw isa JSON3.Object ? _parse_pre_tokenizer(pre_raw) : IdentityPreTokenizer()

    dec_raw = get(parsed, :decoder, nothing)
    dec = dec_raw isa JSON3.Object ? _parse_decoder(dec_raw) : ByteLevelDecoder()

    post_raw = get(parsed, :post_processor, nothing)
    post = post_raw isa JSON3.Object ? _parse_post_processor(post_raw) : PostProcessor()

    added = AddedToken[]
    added_raw = get(parsed, :added_tokens, nothing)
    if added_raw isa AbstractVector
        for at in added_raw
            obj = at::JSON3.Object
            push!(
                added,
                AddedToken(
                    Int(obj[:id]::Integer),
                    String(obj[:content]::AbstractString),
                    _json_bool(obj, :special, false),
                    _json_bool(obj, :lstrip, false),
                    _json_bool(obj, :rstrip, false),
                ),
            )
        end
    end

    return _assemble_tokenizer(model, norm, pre, dec, added, post)
end

# Register the added tokens with the model, which may not list them in its vocab.
function _assemble_tokenizer(
    model, norm, pre, dec, added::Vector{AddedToken}, post::PostProcessor
)
    added_lookup = Dict{String,Int}()
    id_lookup = Dict{Int,String}()
    for at in added
        added_lookup[at.content] = at.id
        id_lookup[at.id] = at.content
        if !haskey(model.vocab, at.content)
            model.vocab[at.content] = at.id
            model.id_to_token[at.id] = at.content
        end
    end
    return Tokenizer(model, norm, pre, dec, added, added_lookup, id_lookup, post)
end

function _split_on_added(tk::Tokenizer, text::AbstractString)
    isempty(tk.added_tokens) &&
        return Tuple{String,Union{Nothing,Int}}[(String(text), nothing)]
    sorted = sort(collect(tk.added_tokens); by=at -> ncodeunits(at.content), rev=true)

    chunks = Tuple{String,Union{Nothing,Int}}[]
    pos = 1
    # A character index, not a byte count: they coincide for ASCII but
    # `ncodeunits` lands mid-character on multi-byte UTF-8 and `SubString` throws.
    n = lastindex(text)
    while pos <= n
        best_start = n + 1
        best_end = 0
        best_at::Union{Nothing,AddedToken} = nothing
        for at in sorted
            r = findnext(at.content, text, pos)
            if r !== nothing && first(r) < best_start
                best_start = first(r)
                best_end = last(r)
                best_at = at
            end
        end
        if best_at === nothing
            push!(chunks, (String(SubString(text, pos, n)), nothing))
            break
        end
        if best_start > pos
            before = SubString(text, pos, prevind(text, best_start))
            # `lstrip` means the token swallows the whitespace in front of it, so
            # the preceding chunk must not keep it.
            best_at.lstrip && (before = rstrip(before))
            isempty(before) || push!(chunks, (String(before), nothing))
        end
        push!(chunks, (best_at.content, best_at.id))
        pos = nextind(text, best_end)
        # `rstrip` does the same on the other side.
        if best_at.rstrip
            while pos <= n && isspace(text[pos])
                pos = nextind(text, pos)
            end
        end
    end
    return chunks
end

"""
    encode(tk, text) -> Vector{Int}

Tokenize `text` to a vector of 0-indexed token IDs (matching HF
convention). Added tokens (e.g. `<|endoftext|>`) appearing verbatim in
`text` are emitted as their dedicated IDs; everything else is run through
the normalizer, the pre-tokenizer and the segmentation model. The
post-processor's special tokens are added unless `add_special_tokens=false`.
"""
function encode(tk::Tokenizer, text::AbstractString; add_special_tokens::Bool=true)
    ids = Int[]
    for (chunk, special_id) in _split_on_added(tk, text)
        if special_id !== nothing
            push!(ids, special_id)
        else
            isempty(chunk) && continue
            normalized = apply_norm(tk.normalizer, chunk)
            for pt in apply_pre(tk.pre_tokenizer, [normalized])
                append!(ids, encode_word(tk.model, pt))
            end
        end
    end

    return add_special_tokens ? _apply_post(tk, ids) : ids
end

function _apply_post(tk::Tokenizer, ids::Vector{Int})
    post = tk.post_processor
    isempty(post.prefix_ids) && isempty(post.suffix_ids) && return ids
    return vcat(post.prefix_ids, ids, post.suffix_ids)
end

function _n_special(tk::Tokenizer)
    return length(tk.post_processor.prefix_ids) + length(tk.post_processor.suffix_ids)
end

# Checkpoints spell their padding token a few different ways, and decoder-only
# models usually declare none at all.
const _PAD_TOKEN_CONTENTS = ("<pad>", "[PAD]", "<|pad|>", "<|padding|>")

"""
    pad_token_id(tk) -> Union{Nothing, Int}

The id of the checkpoint's padding token, read from the added-tokens table, or
`nothing` when it declares none. GPT-2 and most decoder-only models have no pad
token, so [`encode_batch`](@ref) needs an explicit `pad_id` for those, which is
the same requirement HF imposes.
"""
function pad_token_id(tk::Tokenizer)
    for at in tk.added_tokens
        at.content in _PAD_TOKEN_CONTENTS && return at.id
    end
    return nothing
end

"""
    encode_batch(tk, texts; add_special_tokens = true, padding = :longest,
                 truncation = false, max_length = nothing,
                 pad_id = pad_token_id(tk), pad_side = :right)
        -> (ids, mask)

Tokenize several texts into one rectangular batch. `ids` is a `(seq, batch)`
matrix of token ids, the layout the models take, and `mask` is a `Bool` matrix of
the same shape that is `true` at real tokens and `false` at padding.

`padding` is `:longest` (pad to the longest sequence in the batch) or
`:max_length` (pad to `max_length`). `truncation` cuts sequences to `max_length`,
reserving room for the post-processor's special tokens so a truncated sequence
still ends the way the model expects. `pad_side` is `:right` for encoders and
`:left` for decoder generation, where padding on the right would sit between the
prompt and the first generated token.

Padding a checkpoint with no pad token raises rather than guessing an id; pass
`pad_id` (the EOS id is the usual choice) to say what to use.
"""
function encode_batch(
    tk::Tokenizer,
    texts::AbstractVector{<:AbstractString};
    add_special_tokens::Bool=true,
    padding::Symbol=:longest,
    truncation::Bool=false,
    max_length::Union{Nothing,Integer}=nothing,
    pad_id::Union{Nothing,Integer}=pad_token_id(tk),
    pad_side::Symbol=:right,
)
    padding in (:longest, :max_length) ||
        throw(ArgumentError("padding must be :longest or :max_length, got :$(padding)"))
    pad_side in (:right, :left) ||
        throw(ArgumentError("pad_side must be :right or :left, got :$(pad_side)"))
    (padding === :max_length || truncation) &&
        isnothing(max_length) &&
        throw(ArgumentError("padding=:max_length and truncation=true both need max_length"))

    rows = Vector{Vector{Int}}(undef, length(texts))
    for (i, text) in enumerate(texts)
        ids = encode(tk, text; add_special_tokens=false)
        if truncation
            # Leave room for the specials so truncation cannot drop the trailing
            # separator the model expects.
            room = add_special_tokens ? max_length - _n_special(tk) : max_length
            room < 0 && throw(
                ArgumentError(
                    "max_length=$(max_length) is shorter than the $(_n_special(tk)) " *
                    "special tokens this tokenizer adds",
                ),
            )
            length(ids) > room && (ids = ids[1:room])
        end
        rows[i] = add_special_tokens ? _apply_post(tk, ids) : ids
    end

    width = padding === :max_length ? Int(max_length) : maximum(length, rows; init=0)
    if any(r -> length(r) < width, rows) && isnothing(pad_id)
        throw(
            ArgumentError(
                "this tokenizer declares no padding token; pass `pad_id` (the EOS " *
                "id is the usual choice) to pad a batch",
            ),
        )
    end

    ids = fill(isnothing(pad_id) ? 0 : Int(pad_id), width, length(rows))
    mask = falses(width, length(rows))
    for (j, row) in enumerate(rows)
        n = min(length(row), width)
        offset = pad_side === :right ? 0 : width - n
        for i in 1:n
            ids[offset + i, j] = row[i]
            mask[offset + i, j] = true
        end
    end
    return ids, mask
end

"""
    load_wordpiece_from_vocab_txt(path; lowercase=true, strip_accents=true, unk_token="[UNK]") -> Tokenizer

Legacy loader for BERT checkpoints that ship a `vocab.txt` instead of a
`tokenizer.json`. Each non-empty line of the file becomes a vocab entry
keyed on its 0-indexed line number. Constructs a `WordPieceModel` +
`BertNormalizer` (lowercase + accent strip by default) +
`BertPreTokenizer` + `WordPieceDecoder` matching the BERT-base convention.
`path` may be the `vocab.txt` file itself or a directory containing one.
"""
function load_wordpiece_from_vocab_txt(
    path::AbstractString;
    lowercase::Bool=true,
    strip_accents::Bool=true,
    unk_token::AbstractString="[UNK]",
)
    file = isdir(path) ? joinpath(path, "vocab.txt") : path
    isfile(file) || throw(ArgumentError("vocab.txt not found at $(file)"))

    vocab = Dict{String,Int}()
    open(file) do io
        for (i, line) in enumerate(eachline(io))
            tok = strip(line, '\n')
            vocab[String(tok)] = i - 1
        end
    end

    model = WordPieceModel(vocab; unk_token=unk_token)
    normalizer = BertNormalizer(;
        clean_text=true,
        handle_chinese_chars=true,
        strip_accents=strip_accents,
        lowercase=lowercase,
    )
    pre = BertPreTokenizer()
    decoder = WordPieceDecoder("##", true)

    return Tokenizer(
        model,
        normalizer,
        pre,
        decoder,
        AddedToken[],
        Dict{String,Int}(),
        Dict{Int,String}(),
    )
end

# Separator inserted between regular tokens before the decoder sees the
# concatenated stream. ByteLevel decoders expect tokens jammed together
# (the `Ġ` prefix already marks word boundaries); WordPiece decoders
# expect them space-separated so they can strip the `" ##"` join.
_token_separator(::Decoder) = ""
_token_separator(::WordPieceDecoder) = " "
function _token_separator(d::SequenceDecoder)
    return isempty(d.steps) ? "" : _token_separator(d.steps[1])
end

_decodes_bytes(::Decoder) = false
_decodes_bytes(::ByteLevelDecoder) = true
_decodes_bytes(d::SequenceDecoder) = any(_decodes_bytes, d.steps)

"""
    decode(tk, ids; skip_special_tokens=false) -> String

Reverse [`encode`](@ref). Regular tokens are accumulated and joined
with the decoder-specific separator before being passed through the
decoder pipeline; added tokens are rendered verbatim. With
`skip_special_tokens=true`, added tokens marked `special` are omitted.
"""
function decode(
    tk::Tokenizer, ids::AbstractVector{<:Integer}; skip_special_tokens::Bool=false
)
    special_ids = Set{Int}(at.id for at in tk.added_tokens if at.special)
    out = IOBuffer()
    buffer = String[]
    sep = _token_separator(tk.decoder)
    bytes = _decodes_bytes(tk.decoder)

    function flush!()
        isempty(buffer) && return nothing
        joined = join(buffer, sep)
        print(out, apply_dec(tk.decoder, joined))
        return empty!(buffer)
    end

    for id in ids
        if haskey(tk.id_lookup, id)
            if skip_special_tokens && id in special_ids
                bytes && flush!()
                continue
            end
            if bytes
                # Byte-level pipelines decode bytes, so an added token has to
                # bypass the decoder and be emitted literally.
                flush!()
                print(out, tk.id_lookup[id])
            else
                # Other pipelines keep added tokens in the stream, as HF does:
                # WordPiece spaces them like any token, and SentencePiece's
                # leading-space strip then applies only to the very start.
                push!(buffer, tk.id_lookup[id])
            end
        else
            tok = get(tk.model.id_to_token, id, nothing)
            tok === nothing && throw(KeyError(id))
            push!(buffer, tok)
        end
    end
    flush!()
    return String(take!(out))
end

include("gguf.jl")

end # module Tokenizers
