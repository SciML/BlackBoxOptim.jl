include("helper.jl")
using Random

struct GeneratedColumns
    n::Int
end

Base.size(directions::GeneratedColumns, dim::Int) = (directions.n, 2 * directions.n)[dim]

function Base.getindex(directions::GeneratedColumns, ::Colon, j::Int)
    column = zeros(directions.n)
    column[mod1(j, directions.n)] = j <= directions.n ? 1.0 : -1.0
    return column
end

struct Compass <: BlackBoxOptim.DirectionGenerator
    n::Int
end

BlackBoxOptim.directions_for_k(generator::Compass, k) = GeneratedColumns(generator.n)

@testset "Generating set search" begin

    ss = RectSearchSpace(3, (0.0, 1.0))
    @test BlackBoxOptim.calc_initial_step_size(ss) == (0.5 * (1.0 - 0.0))

    ss = RectSearchSpace(3, (-1.2, 42.0))
    @test BlackBoxOptim.calc_initial_step_size(ss, 0.8) == (0.8 * (42.0 + 1.2))

end

@testset "Generating set search trials" begin
    function searcher(objective, directions; dims = 2)
        problem = FunctionBasedProblem(
            objective, "Test GSS", MinimizingFitnessScheme, RectSearchSpace(dims, (-5.0, 5.0))
        )
        return bbsetup(
            problem; Method = :generating_set_search,
            DirectionGenerator = BlackBoxOptim.ConstantDirectionGen(directions),
            RandomDirectionOrder = false,
        ).optimizer
    end

    @testset "Index-only direction columns" begin
        quadratic(x) = sum(abs2, x)
        for generator in (Compass(2), BlackBoxOptim.compass_search_directions(2))
            Random.seed!(123)
            result = bboptimize(
                quadratic; Method = :generating_set_search, NumDimensions = 2,
                SearchRange = (-5.0, 5.0), DirectionGenerator = generator,
                MaxSteps = 1000, TraceMode = :silent,
            )
            @test best_fitness(result) < 1.0e-12
        end
    end

    @testset "Singleton direction dimensions" begin
        calls = Ref(0)
        objective(x) = (calls[] += 1; 0.0)
        directions = ones(1, 1)

        opt = searcher(objective, directions)
        @test calls[] == 1
        @test_throws DimensionMismatch BlackBoxOptim.step!(opt)
        @test calls[] == 1

        opt = searcher(objective, directions; dims = 1)
        @test calls[] == 2
        BlackBoxOptim.step!(opt)
        @test calls[] == 3
    end

    @testset "Dense trial allocations" begin
        n = 64
        directions = BlackBoxOptim.compass_search_directions(n).directions
        opt = searcher(x -> 0.0, directions; dims = n)
        BlackBoxOptim.step!(opt)
        evals = BlackBoxOptim.num_evals(opt.evaluator)
        allocated = @allocated BlackBoxOptim.step!(opt)

        @test BlackBoxOptim.num_evals(opt.evaluator) == evals + size(directions, 2)
        @test allocated < 3 * sizeof(directions) ÷ 2
    end

    @testset "Objective can retain trial vectors" begin
        trials = Vector{Float64}[]
        snapshots = Vector{Float64}[]
        function retain(x)
            push!(trials, x)
            push!(snapshots, copy(x))
            return -Float64(length(trials))
        end

        opt = searcher(retain, reshape([1.0, 0.0], 2, 1))
        BlackBoxOptim.step!(opt)
        BlackBoxOptim.step!(opt)

        @test length(trials) == 3
        @test length(IdDict(x => nothing for x in trials)) == length(trials)
        @test trials == snapshots
        @test BlackBoxOptim.candidate(opt) == snapshots[end]
        @test opt.xfitness == -3.0
    end

    @testset "Empty direction set" begin
        opt = searcher(x -> sum(abs2, x), zeros(2, 0))
        x = BlackBoxOptim.candidate(opt)
        initial_step = opt.step_size
        BlackBoxOptim.step!(opt)
        @test BlackBoxOptim.candidate(opt) === x
        @test opt.step_size == initial_step * opt.step_size_phi
        @test BlackBoxOptim.num_evals(opt.evaluator) == 1
    end

    @testset "Trial objective error propagates" begin
        fail = Ref(false)
        objective(x) = fail[] ? throw(DomainError(x)) : sum(abs2, x)
        opt = searcher(objective, reshape([1.0, 0.0], 2, 1))
        x = BlackBoxOptim.candidate(opt)
        fail[] = true
        @test_throws DomainError BlackBoxOptim.step!(opt)
        @test BlackBoxOptim.candidate(opt) === x
    end
end
