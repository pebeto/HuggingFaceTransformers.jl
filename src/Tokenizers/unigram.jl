# SentencePiece Unigram model: best-segmentation Viterbi over a vocab of
# (token, log-probability) pairs, optionally with byte-fallback for
# out-of-vocabulary characters.

"""
    TrieNode

Byte-keyed trie node. `token_id` is non-`nothing` when the path from the
root to this node spells a vocab token (storing that token's 0-indexed
HF ID).
"""
mutable struct TrieNode
    children::Dict{UInt8,TrieNode}
    token_id::Union{Nothing,Int}
end

TrieNode() = TrieNode(Dict{UInt8,TrieNode}(), nothing)

function _trie_insert!(root::TrieNode, token::AbstractString, token_id::Integer)
    node = root
    for byte in codeunits(token)
        child = get(node.children, byte, nothing)
        if child === nothing
            child = TrieNode()
            node.children[byte] = child
        end
        node = child
    end
    node.token_id = Int(token_id)
    return root
end

"""
    UnigramModel

SentencePiece-Unigram tokenizer. `vocab` and `id_to_token` provide the
usual Dict-shaped views (so the added-token grafting in
`load_tokenizer` works the same way as for BPE). `scores` is indexed by
HF token ID (i.e. `scores[id + 1]` gives the log-probability of the
token with HF ID `id`). A character no piece covers costs `unk_score`, the
lowest score minus 10, as in SentencePiece. `byte_fallback` spells such
characters as their `<0xHH>` byte tokens rather than `unk_id`, with
`byte_to_id[byte + 1]` giving the HF ID of each byte token.

The `trie` is built once at construction and indexes only the original
vocab, not added tokens, which are matched upstream in
`_split_on_added`.
"""
mutable struct UnigramModel
    vocab::Dict{String,Int}
    id_to_token::Dict{Int,String}
    scores::Vector{Float64}
    unk_id::Union{Nothing,Int}
    unk_token::Union{Nothing,String}
    unk_score::Float64
    byte_fallback::Bool
    byte_to_id::Vector{Union{Nothing,Int}}   # length 256; nothing if missing
    trie::TrieNode
end

"""
    UnigramModel(vocab; unk_id=nothing, byte_fallback=false)

Construct a `UnigramModel` from `vocab`, HF's list of `(token, score)` pairs,
assigning 0-indexed IDs in order. When `byte_fallback` is true, the constructor
scans for `<0xHH>` tokens and records their IDs into the `byte_to_id`
lookup; missing byte tokens leave `nothing` in the slot.
"""
function UnigramModel(
    vocab::AbstractVector{<:Tuple{AbstractString,Real}};
    unk_id::Union{Nothing,Integer}=nothing,
    byte_fallback::Bool=false,
)
    vocab_dict = Dict{String,Int}()
    id_to_token = Dict{Int,String}()
    scores = Vector{Float64}(undef, length(vocab))
    for (i, (tok, score)) in enumerate(vocab)
        id = i - 1
        vocab_dict[String(tok)] = id
        id_to_token[id] = String(tok)
        scores[i] = score
    end

    unk_id_int = unk_id === nothing ? nothing : Int(unk_id)
    unk_tok = unk_id_int === nothing ? nothing : get(id_to_token, unk_id_int, nothing)
    unk_score = (isempty(scores) ? 0.0 : minimum(scores)) - 10.0

    byte_to_id = Vector{Union{Nothing,Int}}(nothing, 256)
    if byte_fallback
        for b in 0x00:0xff
            tok = "<0x" * uppercase(string(b; base=16, pad=2)) * ">"
            id = get(vocab_dict, tok, nothing)
            byte_to_id[Int(b) + 1] = id
        end
    end

    trie = TrieNode()
    for (i, (tok, _)) in enumerate(vocab)
        _trie_insert!(trie, tok, i - 1)
    end

    return UnigramModel(
        vocab_dict,
        id_to_token,
        scores,
        unk_id_int,
        unk_tok,
        unk_score,
        byte_fallback,
        byte_to_id,
        trie,
    )
end

# Find every vocab token that prefix-matches `text` starting at byte
# offset `start`, shortest first. Returns `(token_id, length_in_bytes)` pairs.
function _trie_matches(root::TrieNode, text::AbstractString, start::Int)
    matches = Tuple{Int,Int}[]
    node = root
    n = sizeof(text)
    j = start
    while j <= n
        byte = codeunit(text, j)
        child = get(node.children, byte, nothing)
        child === nothing && break
        node = child
        j += 1
        if node.token_id !== nothing
            push!(matches, (node.token_id, j - start))
        end
    end
    return matches
end

"""
    encode_word(model::UnigramModel, text) -> Vector{Int}

Best-segmentation (Viterbi) encode `text` into 0-indexed token IDs, as HF's
`Unigram` does it. The lattice steps from character to character: each vocab
piece starting at a character is an edge weighted by its score, and a character
with no single-character piece gets an unknown edge at `unk_score`. Ties keep the
edge found first, shorter pieces before longer ones. Adjacent unknown characters
fuse into one unknown piece, which becomes its `<0xHH>` byte tokens with
`byte_fallback`, or `unk_id`.
"""
function encode_word(model::UnigramModel, text::AbstractString)
    isempty(text) && return Int[]
    text = String(text)
    n = ncodeunits(text)
    best_score = zeros(Float64, n + 1)
    # `(start, id)` of the best edge ending at each byte; `start == 0` marks no edge.
    best_back = fill((0, 0), n + 1)

    i = 1
    while i <= n
        len = ncodeunits(text[i])
        here = best_score[i]
        has_single = false
        for (tok_id, tok_len) in _trie_matches(model.trie, text, i)
            j = i + tok_len
            # A piece ending inside a character cannot start the next edge.
            j <= n && !isvalid(text, j) && continue
            candidate = here + model.scores[tok_id + 1]
            if best_back[j][1] == 0 || candidate > best_score[j]
                best_score[j] = candidate
                best_back[j] = (i, tok_id)
            end
            tok_len == len && (has_single = true)
        end
        if !has_single
            isnothing(model.unk_id) &&
                throw(ArgumentError("Unigram model has no unk_id for $(repr(text[i]))"))
            j = i + len
            candidate = here + model.unk_score
            if best_back[j][1] == 0 || candidate > best_score[j]
                best_score[j] = candidate
                best_back[j] = (i, model.unk_id)
            end
        end
        i += len
    end

    pieces = Tuple{String,Bool}[]   # (text, is_unk), from the end
    pos = n + 1
    while pos > 1
        start, id = best_back[pos]
        piece = text[start:prevind(text, pos)]
        if id == model.unk_id && !isempty(pieces) && last(pieces)[2]
            pieces[end] = (piece * first(last(pieces)), true)
        else
            push!(pieces, (piece, id == model.unk_id))
        end
        pos = start
    end

    ids = Int[]
    for (piece, _) in Iterators.reverse(pieces)
        id = get(model.vocab, piece, nothing)
        if isnothing(id) && model.byte_fallback
            bytes = [model.byte_to_id[Int(b) + 1] for b in codeunits(piece)]
            if all(!isnothing, bytes)
                append!(ids, bytes)
                continue
            end
        end
        push!(ids, something(id, model.unk_id))
    end
    return ids
end
