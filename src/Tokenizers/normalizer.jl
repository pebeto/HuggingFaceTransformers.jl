# Normalization pipeline. Decoder-only models in the HuggingFaceTransformers set (Llama,
# Mistral, Qwen, …) tokenize raw bytes and don't need normalization, so
# `Tokenizer` defaulted to skipping this stage. BERT-family encoders need
# it: lowercasing for `*-uncased` checkpoints, optional NFD-based accent
# stripping, control-char cleanup.

using Unicode

abstract type Normalizer end

"""
    IdentityNormalizer

Pass text through unchanged. The default for every model family that
doesn't ship a normalizer in its `tokenizer.json`.
"""
struct IdentityNormalizer <: Normalizer end

apply_norm(::IdentityNormalizer, s::AbstractString) = String(s)

"""
    BertNormalizer

Mirrors HuggingFace's `BertNormalizer`. Each step is independently
toggleable:

- `clean_text`: drop NUL, U+FFFD and every control, format, private-use and
  unassigned character, then turn tabs, newlines and other Unicode whitespace
  into a plain space.
- `handle_chinese_chars`: pad every CJK ideograph with surrounding spaces
  so the pre-tokenizer treats each ideograph as its own token (BERT's
  Chinese segmentation convention).
- `strip_accents`: NFD-decompose and drop combining marks (Unicode
  category `Mn`).
- `lowercase`: Unicode-aware lowercasing.
"""
Base.@kwdef struct BertNormalizer <: Normalizer
    clean_text::Bool = true
    handle_chinese_chars::Bool = true
    strip_accents::Bool = true
    lowercase::Bool = true
end

# CJK ranges per the BERT reference implementation.
@inline _is_cjk_char(c::Char) =
    let cp = UInt32(c)
        (0x4E00 <= cp <= 0x9FFF) ||
            (0x3400 <= cp <= 0x4DBF) ||
            (0x20000 <= cp <= 0x2A6DF) ||
            (0x2A700 <= cp <= 0x2B73F) ||
            (0x2B740 <= cp <= 0x2B81F) ||
            (0x2B820 <= cp <= 0x2CEAF) ||
            (0xF900 <= cp <= 0xFAFF) ||
            (0x2F800 <= cp <= 0x2FA1F)
    end

const _OTHER_CATEGORIES = (
    Base.Unicode.UTF8PROC_CATEGORY_CC,
    Base.Unicode.UTF8PROC_CATEGORY_CF,
    Base.Unicode.UTF8PROC_CATEGORY_CN,
    Base.Unicode.UTF8PROC_CATEGORY_CO,
    Base.Unicode.UTF8PROC_CATEGORY_CS,
)

# HF's `is_control`: Unicode's "Other" categories, except the three whitespace controls.
function _bert_drops(c::Char)
    return c in ('\0', '\ufffd') ||
           !(c in ('\t', '\n', '\r')) && Base.Unicode.category_code(c) in _OTHER_CATEGORIES
end

function apply_norm(n::BertNormalizer, s::AbstractString)
    str = String(s)

    if n.clean_text
        str = map(c -> _is_white_space(c) ? ' ' : c, filter(!_bert_drops, str))
    end

    if n.handle_chinese_chars
        io = IOBuffer()
        for c in str
            if _is_cjk_char(c)
                print(io, ' ', c, ' ')
            else
                print(io, c)
            end
        end
        str = String(take!(io))
    end

    if n.strip_accents
        decomposed = Unicode.normalize(str, :NFD)
        # Strip combining marks (Unicode category Mn).
        str = replace(decomposed, r"\p{Mn}" => "")
    end

    if n.lowercase
        str = lowercase(str)
    end

    return str
end

"""
    PrependNormalizer

Prepend a fixed string to the input. SentencePiece checkpoints (Llama 2,
Mistral, Phi-3) prepend `▁` so the first word carries the same word-boundary marker as
every later one.
"""
struct PrependNormalizer <: Normalizer
    prepend::String
end

function apply_norm(n::PrependNormalizer, s::AbstractString)
    return isempty(s) ? "" : n.prepend * String(s)
end

"""
    ReplaceNormalizer

String substitution, of a literal or a regex. SentencePiece checkpoints pair
this with [`PrependNormalizer`](@ref) to turn spaces into `▁`, which is what
makes a word boundary visible to a BPE model that has no pre-tokenizer.
"""
struct ReplaceNormalizer <: Normalizer
    pattern::Union{String,Regex}
    content::String
end

function apply_norm(n::ReplaceNormalizer, s::AbstractString)
    return replace(String(s), n.pattern => n.content)
end

"""
    SequenceNormalizer

Apply several normalizers in order, which is how `tokenizer.json` expresses a
pipeline such as prepend-then-replace.
"""
struct SequenceNormalizer <: Normalizer
    normalizers::Vector{Normalizer}
end

function apply_norm(n::SequenceNormalizer, s::AbstractString)
    out = String(s)
    for step in n.normalizers
        out = apply_norm(step, out)
    end
    return out
end

"""
    UnicodeNormalizer

One of the Unicode normalization forms (`NFC`, `NFD`, `NFKC`, `NFKD`).
"""
struct UnicodeNormalizer <: Normalizer
    form::Symbol
end

apply_norm(n::UnicodeNormalizer, s::AbstractString) = Unicode.normalize(String(s), n.form)

"""
    LowercaseNormalizer

Unicode-aware lowercasing, as a standalone step rather than a
[`BertNormalizer`](@ref) flag.
"""
struct LowercaseNormalizer <: Normalizer end

apply_norm(::LowercaseNormalizer, s::AbstractString) = lowercase(String(s))

# HF's `Strip`: Unicode whitespace off either end.
struct StripNormalizer <: Normalizer
    left::Bool
    right::Bool
end

function apply_norm(n::StripNormalizer, s::AbstractString)
    out = String(s)
    n.left && (out = String(lstrip(_is_white_space, out)))
    n.right && (out = String(rstrip(_is_white_space, out)))
    return out
end

# HF's `StripAccents` drops every combining mark; it is paired with an NFD or
# NFKD step that first splits accents off their letters.
struct StripAccentsNormalizer <: Normalizer end

const _MARK_CATEGORIES = (
    Base.Unicode.UTF8PROC_CATEGORY_MN,
    Base.Unicode.UTF8PROC_CATEGORY_MC,
    Base.Unicode.UTF8PROC_CATEGORY_ME,
)

function apply_norm(::StripAccentsNormalizer, s::AbstractString)
    return filter(c -> !(Base.Unicode.category_code(c) in _MARK_CATEGORIES), String(s))
end

# HF's `Nmt`, SentencePiece's NMT cleanup: control characters are dropped and
# a few space-like code points become a plain space.
struct NmtNormalizer <: Normalizer end

function _nmt_drops(c::Char)
    return (
        cp = UInt32(c);
        0x01 <= cp <= 0x08 || cp == 0x0B || 0x0E <= cp <= 0x1F || cp in (0x7F, 0x8F, 0x9F)
    )
end
function _nmt_space(c::Char)
    return (
        cp = UInt32(c);
        cp in (0x09, 0x0A, 0x0C, 0x0D, 0x1680, 0x2028, 0x2029, 0x2581, 0xFEFF, 0xFFFD) ||
            0x200B <= cp <= 0x200F
    )
end

function apply_norm(::NmtNormalizer, s::AbstractString)
    return map(c -> _nmt_space(c) ? ' ' : c, filter(!_nmt_drops, String(s)))
end

"""
    PrecompiledNormalizer(charsmap::Vector{UInt8})

SentencePiece's compiled normalization rules (`precompiled_charsmap`, usually its
NFKC-based `nmt_nfkc`): a double-array trie over UTF-8 sequences whose leaves
point into a blob of replacement strings. As HF's `Precompiled` does, each
grapheme shorter than six bytes is looked up whole first, then character by
character, and a lookup takes the shortest key that prefixes the text.
"""
struct PrecompiledNormalizer <: Normalizer
    trie::Vector{UInt32}
    normalized::Vector{UInt8}
end

function PrecompiledNormalizer(charsmap::Vector{UInt8})
    trie_size = Int(ltoh(reinterpret(UInt32, charsmap[1:4])[1]))
    trie = ltoh.(reinterpret(UInt32, charsmap[5:(4 + trie_size)]))
    return PrecompiledNormalizer(collect(trie), charsmap[(5 + trie_size):end])
end

# Darts-clone's unit encoding.
_da_has_leaf(u::UInt32) = (u >> 8) & 0x1 == 0x1
_da_value(u::UInt32) = Int(u & 0x7fffffff)
_da_label(u::UInt32) = u & 0x800000ff
_da_offset(u::UInt32) = Int((u >> 10) << ((u & 0x200) >> 6))

function _precompiled_lookup(n::PrecompiledNormalizer, key::AbstractString)
    pos = _da_offset(n.trie[1])
    for c in codeunits(key)
        c == 0x00 && break
        pos ⊻= Int(c)
        unit = n.trie[pos + 1]
        _da_label(unit) == c || return nothing
        pos ⊻= _da_offset(unit)
        if _da_has_leaf(unit)
            start = _da_value(n.trie[pos + 1]) + 1
            stop = something(
                findnext(==(0x00), n.normalized, start), length(n.normalized) + 1
            )
            return String(n.normalized[start:(stop - 1)])
        end
    end
    return nothing
end

function apply_norm(n::PrecompiledNormalizer, s::AbstractString)
    out = IOBuffer()
    for g in Unicode.graphemes(String(s))
        if ncodeunits(g) < 6
            whole = _precompiled_lookup(n, g)
            if !isnothing(whole)
                print(out, whole)
                continue
            end
        end
        for c in g
            print(out, something(_precompiled_lookup(n, string(c)), c))
        end
    end
    return String(take!(out))
end
