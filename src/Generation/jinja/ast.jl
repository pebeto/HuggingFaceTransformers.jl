abstract type TmplExpr end

struct LiteralExpr{T} <: TmplExpr
    value::T
end
struct NameExpr <: TmplExpr
    name::String
end
struct AttrExpr <: TmplExpr
    obj::TmplExpr
    name::String
end
struct ItemExpr <: TmplExpr
    obj::TmplExpr
    key::TmplExpr
end
struct SliceExpr <: TmplExpr
    obj::TmplExpr
    start::Union{Nothing,TmplExpr}
    stop::Union{Nothing,TmplExpr}
    step::Union{Nothing,TmplExpr}
end
struct BinOpExpr <: TmplExpr
    op::Symbol
    left::TmplExpr
    right::TmplExpr
end
struct UnaryOpExpr <: TmplExpr
    op::Symbol
    operand::TmplExpr
end
struct BoolOpExpr <: TmplExpr
    op::Symbol
    operands::Vector{TmplExpr}
end
struct TestExpr <: TmplExpr
    target::TmplExpr
    name::String
    negated::Bool
end
struct FilterExpr <: TmplExpr
    target::TmplExpr
    name::String
    args::Vector{TmplExpr}
    kwargs::Vector{Pair{String,TmplExpr}}
end
function FilterExpr(target::TmplExpr, name::AbstractString)
    return FilterExpr(target, String(name), TmplExpr[], Pair{String,TmplExpr}[])
end
# `a if cond else b`; a missing `else` yields undefined, as in Jinja.
struct ConditionalExpr <: TmplExpr
    cond::TmplExpr
    then::TmplExpr
    otherwise::Union{Nothing,TmplExpr}
end
struct ListExpr <: TmplExpr
    items::Vector{TmplExpr}
end
struct CallExpr <: TmplExpr
    func::String
    args::Vector{TmplExpr}
    kwargs::Vector{Pair{String,TmplExpr}}
end
# `obj.name(args...)`: a Python method on a string or dict.
struct MethodCallExpr <: TmplExpr
    obj::TmplExpr
    name::String
    args::Vector{TmplExpr}
end

abstract type TmplNode end

struct TextNode <: TmplNode
    text::String
end
struct OutputNode <: TmplNode
    expr::TmplExpr
end
struct IfNode <: TmplNode
    branches::Vector{Tuple{TmplExpr,Vector{TmplNode}}}
    else_body::Union{Nothing,Vector{TmplNode}}
end
struct ForNode <: TmplNode
    vars::Vector{String}          # several names unpack each item: `for k, v in d.items()`
    iter::TmplExpr
    body::Vector{TmplNode}
end
struct MacroNode <: TmplNode
    name::String
    params::Vector{String}
    defaults::Vector{Union{Nothing,TmplExpr}}
    body::Vector{TmplNode}
end
struct SetNode <: TmplNode
    name::String
    attr::Union{Nothing,String}   # `set ns.attr = ...` assigns into a namespace
    expr::TmplExpr
end
struct LoopControlNode <: TmplNode
    kind::Symbol                  # :break or :continue
end
