"""
An ordered set of dicts that are examined one after another to find the parameter value.
Returns nothing if no param setting is found in any of the dicts.
"""
mutable struct DictChain{K, V} <: AbstractDict{K, V}
    dicts::Vector{AbstractDict{K, V}}  # First dict is searched first and then in order until the last

    DictChain{K, V}(dicts::Vector{AbstractDict{K, V}}) where {K, V} = new{K, V}(dicts)

    # empty dicts vector
    DictChain{K, V}() where {K, V} = new(Vector{AbstractDict{K, V}}())

    DictChain{K, V}(dicts::AbstractDict{K, V}...) where {K, V} =
        new(AbstractDict{K, V}[dict for dict in dicts])
end

# (Associative{K,V}...) ctor is not triggered, so here's 1-, 2- and 3-argument
# versions of it, until there's a better way
DictChain(dict::AbstractDict{K, V}) where {K, V} = DictChain{K, V}(dict)
DictChain(dict1::AbstractDict{K, V}, dict2::AbstractDict{K, V}) where {K, V} =
    DictChain{K, V}(dict1, dict2)
DictChain(
    dict1::AbstractDict{K, V},
    dict2::AbstractDict{K, V},
    dict3::AbstractDict{K, V}
) where {K, V} =
    DictChain{K, V}(dict1, dict2, dict3)

function Base.show(io::IO, dc::DictChain)
    print(io, typeof(dc), "[")
    for (i, dict) in enumerate(dc.dicts)
        (i > 1) && print(io, ",")
        show(io, dict)
    end
    return print(io, "]")
end

Base.show(io::IO, ::MIME{Symbol("text/plain")}, dc::DictChain) = show(io, dc)

function Base.getindex(p::DictChain, key)
    if p isa ParamsDictChain && key === :_ArchiveStagnationDefaults
        return flatten(p)[key]
    end
    for d in p.dicts
        haskey(d, key) && return getindex(d, key)
    end
    throw(KeyError(key))
end

function Base.setindex!(p::DictChain{K, V}, value, key) where {K, V}
    isempty(p.dicts) && push!(p.dicts, Dict{K, V}()) # add new dictionary on top
    return setindex!(first(p.dicts), value, key)
end

function Base.haskey(p::DictChain, key)
    if p isa ParamsDictChain && key === :_ArchiveStagnationDefaults
        return haskey(flatten(p), key)
    end
    for d in p.dicts
        haskey(d, key) && return true
    end
    return false
end

Base.get(p::DictChain, key, default = nothing) =
    return haskey(p, key) ? getindex(p, key) : default

# In a merge the last parameter should be prioritized since this is the way
# the normal Julia merge() of dicts works.
Base.merge(p1::DictChain{K, V}, p2::Dict{K, V}) where {K, V} = DictChain{K, V}([p2; p1.dicts])
Base.merge(p1::DictChain{K, V}, p2::DictChain{K, V}) where {K, V} = DictChain{K, V}([p2.dicts; p1.dicts])
Base.merge(p1::Dict{K, V}, p2::DictChain{K, V}) where {K, V} = DictChain{K, V}([p2.dicts; p1])

function Base.merge!(dc::DictChain{K, V}, d::Dict{K, V}) where {K, V}
    insert!(dc.dicts, 1, d)
    return dc
end

Base.merge!(d::Dict{K, V}, dc::DictChain{K, V}) where {K, V} = merge_layers!(d, dc)

function merge_layers!(d::Dict, dc::DictChain)
    for dict in Iterators.reverse(dc.dicts)
        merge_layers!(d, dict)
    end
    return d
end

merge_layers!(d::Dict, layer::AbstractDict) = merge!(d, layer)

# since Base.merge(Dict, Dict) generates Dict, we need another name
# for operation that generates DictChain.
# The difference between chain() and merge() for other argument types is that
# merge() grows horizontally (extends dicts vector),
# whereas chain() grows vertically
# (references its two arguments in the new 2-element dicts vector)
"""
    chain(p1::AbstractDict, p2::AbstractDict, ...)

Create a `DictChain` where later arguments have higher lookup priority.
"""
chain(p1::AbstractDict{K, V}, p2::AbstractDict{K, V}) where {K, V} = DictChain(p2, p1)
chain(p1::AbstractDict{K, V}, p2::AbstractDict{K, V}...) where {K, V} = DictChain(chain(p2...), p1)

"""
    flatten(parameters)

Convert chained parameter dictionaries to a single dictionary.
"""
flatten(d::AbstractDict) = d
flatten(d::DictChain{K, V}) where {K, V} = convert(Dict{K, V}, d)

Base.convert(::Type{Dict{K, V}}, dc::DictChain{K, V}) where {K, V} = merge!(Dict{K, V}(), dc)

function Base.delete!(p::DictChain, key)
    for d in p.dicts
        delete!(d, key)
    end
    return p
end

"""
The parameters storage type for `BlackBoxOptim`.
"""
const Parameters = AbstractDict{Symbol, Any}

"""
The default parameters storage in `BlackBoxOptim`.
"""
const ParamsDict = Dict{Symbol, Any}

"""
The default chained parameter storage in `BlackBoxOptim`.
"""
const ParamsDictChain = DictChain{Symbol, Any}

function Base.merge!(d::ParamsDict, params::ParamsDictChain)
    supplied = supplied_stagnation_limit(chain(d, params))
    merge_layers!(d, params)
    # A default marker from a different layer can change meaning once merged.
    if supplied !== supplied_stagnation_limit(d)
        d[:_ArchiveStagnationDefaults] = isnothing(supplied) ? d[:MaxStepsWithoutProgress] : true
    end
    return d
end

# Dict constructors and collect iterate over the same effective pairs as convert.
Base.length(params::ParamsDictChain) = length(flatten(params))

function Base.iterate(params::ParamsDictChain, state = (flatten(params),))
    next = iterate(state...)
    next === nothing && return nothing
    pair, index = next
    return pair, (first(state), index)
end

"""
The default placeholder value for parameters argument.
"""
const EMPTY_PARAMS = ParamsDict()

kwargs2dict(kwargs...) = ParamsDict(kwargs...)
