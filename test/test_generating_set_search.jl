include("helper.jl")

@testset "Generating set search" begin

    ss = RectSearchSpace(3, (0.0, 1.0))
    @test BlackBoxOptim.calc_initial_step_size(ss) == (0.5 * (1.0 - 0.0))

    ss = RectSearchSpace(3, (-1.2, 42.0))
    @test BlackBoxOptim.calc_initial_step_size(ss, 0.8) == (0.8 * (42.0 + 1.2))

end

@testset "Generating set search trials" begin
    function searcher(objective, directions)
        problem = FunctionBasedProblem(
            objective, "Test GSS", MinimizingFitnessScheme, RectSearchSpace(2, (-5.0, 5.0))
        )
        return bbsetup(
            problem; Method = :generating_set_search,
            DirectionGenerator = BlackBoxOptim.ConstantDirectionGen(directions),
            RandomDirectionOrder = false,
        ).optimizer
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
