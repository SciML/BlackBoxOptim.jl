include("helper.jl")

@testset "MaxFuncEvals" begin

    # It was reported in an GitHub Issue that MaxFuncEvals doesn't have an effect
    # https://github.com/robertfeldt/BlackBoxOptim.jl/issues/157
    # so we added a test to check this.

    function rosenbrock2d(x)
        return (1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2
    end

    mutable struct MyCounter
        count::Int
    end

    function myfit(c::MyCounter, fitness::Function)
        f(x) = begin
            c.count += 1
            fitness(x)
        end
        return f
    end

    MFE = 10
    c = MyCounter(0)
    res = bboptimize(myfit(c, rosenbrock2d); SearchRange = (-5.0, 5.0), NumDimensions = 2, MaxFuncEvals = MFE)
    @test BlackBoxOptim.stop_reason(res) == "Max number of function evaluations ($MFE) reached"
    @test MFE <= c.count <= (MFE + 20) # Must be at least 10 but can be somewhat higher since might be several evaluations per step of the optimizer

    MFE = 1042
    c = MyCounter(0)
    res = bboptimize(myfit(c, rosenbrock2d); SearchRange = (-5.0, 5.0), NumDimensions = 2, MaxFuncEvals = MFE)
    @test BlackBoxOptim.stop_reason(res) == "Max number of function evaluations ($MFE) reached"
    @test MFE <= c.count <= (MFE + 20) # Must be at least 10 but can be somewhat higher since might be several evaluations per step of the optimizer

end

@testset "MaxStepsWithoutProgress (single objective)" begin
    flat_objective(x) = 1.0
    max_steps_without_progress = 3

    res = bboptimize(
        flat_objective;
        SearchRange = (-5.0, 5.0),
        NumDimensions = 2,
        Method = :random_search,
        MaxSteps = 10_000,
        MaxStepsWithoutProgress = max_steps_without_progress,
        TraceMode = :silent
    )

    @test BlackBoxOptim.stop_reason(res) == "No progress for more than $(max_steps_without_progress) iterations"
    @test BlackBoxOptim.iterations(res) == max_steps_without_progress + 2
end

@testset "MaxStepsWithoutProgress defaults, resets and saved controllers" begin
    opts = (; SearchRange = (-5.0, 5.0), NumDimensions = 2, Method = :random_search, TraceMode = :silent)
    # `bbsetup` calls the objective once to validate it, so step `k` is call `k + 1`.
    improves_at(step) = (calls = Ref(0); x -> (calls[] += 1) > step ? 1.0 : 2.0)

    res = bboptimize(improves_at(10_003); opts..., MaxFuncEvals = 10_500)
    @test best_fitness(res) == 1.0
    effective = parameters(res)
    @test effective[:MaxStepsWithoutProgress] == 0
    for saved_params in (effective, flatten(effective))
        replay = bboptimize(improves_at(10_003), saved_params)
        @test parameters(replay)[:MaxStepsWithoutProgress] == 0
        @test best_fitness(replay) == 1.0
        @test BlackBoxOptim.stop_reason(replay) == "Max number of function evaluations (10500) reached"
    end

    limited = bboptimize(improves_at(10_003), effective; MaxStepsWithoutProgress = 3)
    @test parameters(limited)[:MaxStepsWithoutProgress] == 3
    @test BlackBoxOptim.stop_reason(limited) == "No progress for more than 3 iterations"
    replay = bboptimize(improves_at(10_003), parameters(limited))
    @test BlackBoxOptim.stop_reason(replay) == "No progress for more than 3 iterations"

    res = bboptimize(improves_at(4); opts..., MaxStepsWithoutProgress = 3)
    @test BlackBoxOptim.iterations(res) == 8
    @test best_fitness(res) == 1.0

    ctrl = bbsetup(x -> 1.0; opts..., MaxStepsWithoutProgress = 3)
    @test BlackBoxOptim.iterations(bboptimize(ctrl)) == 5
    @test BlackBoxOptim.iterations(bboptimize(ctrl)) == 4

    # A controller saved without the opt-in marker has no single-objective limit.
    ctrl = bbsetup(improves_at(10_003); opts..., MaxFuncEvals = 10_500)
    delete!(ctrl.parameters, :LimitSingleObjectiveStagnation)
    @test best_fitness(bboptimize(ctrl)) == 1.0

    # `Serialization` reads fields by position, so adding one breaks saved controllers.
    @test fieldcount(BlackBoxOptim.OptRunController) == 26

    ctrl = bbsetup(
        x -> (sum(abs2, x), sum(abs2, x .- 1));
        Method = :borg_moea, FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
        SearchRange = (-5.0, 5.0), NumDimensions = 2, MaxSteps = 10, TraceMode = :silent
    )
    res = bboptimize(ctrl)
    @test BlackBoxOptim.lastrun(ctrl).max_steps_without_progress == 10_000
    @test parameters(res)[:MaxStepsWithoutProgress] == 10_000
end

struct SimpleScalarScheme <: FitnessScheme{Float64} end
BlackBoxOptim.is_minimizing(::SimpleScalarScheme) = true
BlackBoxOptim.is_better(a::Float64, b::Float64, ::SimpleScalarScheme) = a < b

@testset "Disabled stagnation with a custom fitness scheme" begin
    for limit in (NamedTuple(), (; MaxStepsWithoutProgress = 0))
        res = bboptimize(
            x -> 2.0;
            Method = :generating_set_search, FitnessScheme = SimpleScalarScheme(),
            NumDimensions = 2, SearchRange = (-5.0, 5.0), MaxSteps = 20, TraceMode = :silent,
            limit...
        )
        @test best_fitness(res) == 2.0
        @test BlackBoxOptim.stop_reason(res) == "Max number of steps (20) reached"
    end
end

@testset "Enabled stagnation with a custom fitness scheme" begin
    res = bboptimize(
        x -> 2.0;
        Method = :generating_set_search, FitnessScheme = SimpleScalarScheme(),
        NumDimensions = 2, SearchRange = (-5.0, 5.0), MaxSteps = 20,
        MaxStepsWithoutProgress = 3, TraceMode = :silent
    )
    @test best_fitness(res) == 2.0
    @test BlackBoxOptim.iterations(res) == 4
    @test BlackBoxOptim.stop_reason(res) == "No progress for more than 3 iterations"
end
