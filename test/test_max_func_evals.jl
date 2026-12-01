include("helper.jl")
using Distributed: RemoteChannel, workers
using Serialization: deserialize, serialize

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
    function improve_at_step(step)
        # bbsetup calls the objective once before the first optimization step.
        calls = 0
        return x -> begin
            calls += 1
            calls >= step + 1 ? 1.0 : 2.0
        end
    end

    options = (; NumDimensions = 2, Method = :random_search, TraceMode = :silent)
    @testset "Omitted limit permits a late improvement" begin
        res = bboptimize(improve_at_step(10_003); options..., MaxFuncEvals = 10_500)
        @test best_fitness(res) == 1.0
        @test BlackBoxOptim.stop_reason(res) == "Max number of function evaluations (10500) reached"
    end

    @testset "Three consecutive stagnant steps" begin
        stop_reason = "No progress for 3 iterations"
        ctrl = bbsetup(x -> 2.0; options..., MaxSteps = 20, MaxStepsWithoutProgress = 3)
        flat = bboptimize(ctrl)
        @test BlackBoxOptim.stop_reason(flat) == stop_reason
        @test BlackBoxOptim.iterations(flat) == 4

        resumed = bboptimize(ctrl)
        @test BlackBoxOptim.stop_reason(resumed) == stop_reason
        @test BlackBoxOptim.iterations(resumed) == 3

        improved = bboptimize(improve_at_step(4); options..., MaxSteps = 20, MaxStepsWithoutProgress = 3)
        @test BlackBoxOptim.stop_reason(improved) == stop_reason
        @test BlackBoxOptim.iterations(improved) == 7
        @test best_fitness(improved) == 1.0
    end

    @testset "Only valid improvements reset the streak" begin
        function alternating_fitness(improvement_step)
            step = -1 # The first call validates the objective during bbsetup.
            return x -> begin
                step += 1
                isodd(step) ? NaN : (step >= improvement_step ? 1.0 : 2.0)
            end
        end

        flat = bboptimize(alternating_fitness(100); options..., MaxSteps = 12, MaxStepsWithoutProgress = 3)
        @test BlackBoxOptim.stop_reason(flat) == "No progress for 3 iterations"
        @test BlackBoxOptim.iterations(flat) == 5
        @test isnan(best_fitness(flat))

        improved = bboptimize(alternating_fitness(4); options..., ArchiveCapacity = 1, MaxSteps = 12, MaxStepsWithoutProgress = 3)
        @test BlackBoxOptim.stop_reason(improved) == "No progress for 3 iterations"
        @test BlackBoxOptim.iterations(improved) == 7
        @test isnan(best_fitness(improved))
    end

    @testset "Controller construction preserves omitted and explicit limits" begin
        ctrl = bbsetup(x -> 2.0; options..., MaxSteps = 10_050)
        for params in (ctrl.parameters, ParamsDictChain(flatten(ctrl.parameters)))
            run = BlackBoxOptim.OptRunController(BlackBoxOptim.optimizer(ctrl), problem(ctrl), params)
            @test BlackBoxOptim.run!(run) == "Max number of steps (10050) reached"
            @test BlackBoxOptim.num_steps(run) == 10_051
        end

        for limit in (3, 10_000)
            explicit = bbsetup(x -> 2.0; options..., MaxSteps = 10_050, MaxStepsWithoutProgress = limit)
            flat_params = flatten(explicit.parameters)
            for params in (ParamsDictChain(flat_params), chain(flat_params, ParamsDictChain()))
                rebuilt = BlackBoxOptim.OptController(BlackBoxOptim.optimizer(explicit), problem(explicit), params)
                res = bboptimize(rebuilt)
                @test BlackBoxOptim.stop_reason(res) == "No progress for $limit iterations"
                @test BlackBoxOptim.iterations(res) == limit + 1
            end
        end
    end

    @testset "Public API reuses saved budgets" begin
        saved = flatten(parameters(bboptimize(x -> 2.0; options..., MaxSteps = 1)))
        delete!(saved, :_ArchiveStagnationDefaults)
        saved[:MaxSteps] = 10_050
        saved[:MaxStepsWithoutProgress] = 10_000

        reused = bboptimize(improve_at_step(10_003), saved)
        @test BlackBoxOptim.iterations(reused) == 10_051
        @test best_fitness(reused) == 1.0

        explicit = bboptimize(improve_at_step(10_003), saved; MaxStepsWithoutProgress = 10_000)
        @test BlackBoxOptim.iterations(explicit) == 10_001
        @test best_fitness(explicit) == 2.0

        fresh = bboptimize(x -> 2.0, Dict{Symbol, Any}(:MaxStepsWithoutProgress => 10_000); options..., MaxSteps = 10_050)
        @test BlackBoxOptim.iterations(fresh) == 10_001
    end

    @testset "Reusing result parameters across archives" begin
        epsilon = (; Method = :borg_moea, FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true))
        scalar = (; Method = :random_search, FitnessScheme = MinimizingFitnessScheme)
        pair_score(x) = (2.0, 2.0)
        initial = bboptimize(pair_score; epsilon..., NumDimensions = 2, MaxSteps = 1, TraceMode = :silent)

        single = bboptimize(improve_at_step(10_003), flatten(parameters(initial)); scalar..., MaxSteps = 10_050)
        @test best_fitness(single) == 1.0
        @test BlackBoxOptim.iterations(single) == 10_051
        @test parameters(single)[:MaxStepsWithoutProgress] == 0

        # Start from independent scalar parameters so both switch directions are tested.
        flat = bboptimize(x -> 2.0; options..., MaxSteps = 1)
        multi = bboptimize(pair_score, parameters(flat); epsilon..., MaxSteps = 10_050)
        @test BlackBoxOptim.stop_reason(multi) == "No epsilon-progress for more than 10000 iterations"
        @test parameters(multi)[:MaxStepsWithoutProgress] == 10_000

        explicit = bboptimize(
            pair_score; epsilon..., NumDimensions = 2, MaxSteps = 1,
            TraceMode = :silent, MaxStepsWithoutProgress = 10_000
        )
        limited = bboptimize(improve_at_step(10_003), flatten(parameters(explicit)); scalar..., MaxSteps = 10_050)
        @test BlackBoxOptim.stop_reason(limited) == "No progress for 10000 iterations"
        @test BlackBoxOptim.iterations(limited) == 10_001
        @test best_fitness(limited) == 2.0

        # A separate options layer explicitly supplies the same number as the saved default.
        override = Dict{Symbol, Any}(:MaxStepsWithoutProgress => 10_000)
        overridden = chain(parameters(initial), override)
        merged = merge(parameters(initial), override)
        conversions = (
            "chain" => () -> overridden,
            "flatten" => () -> flatten(overridden),
            "merged chain" => () -> merged,
            "typed convert" => () -> convert(Dict{Symbol, Any}, merged),
            "untyped convert" => () -> convert(Dict, merged),
            "copy" => () -> copy(merged),
            "copy!" => () -> copy!(Dict{Symbol, Any}(), merged),
            "merge!" => () -> merge!(Dict{Symbol, Any}(), merged),
            "merge with one argument" => () -> merge(merged),
            "merge with three arguments" => () -> merge(Dict{Symbol, Any}(), merged, Dict{Symbol, Any}()),
            "Dict constructor" => () -> Dict(merged),
            "ParamsDict constructor" => () -> BlackBoxOptim.ParamsDict(merged),
            "collected pairs" => () -> Dict(collect(merged)),
            "pairs iterator" => () -> Dict(pairs(merged)),
            "pairs from indexed keys" => () -> Dict(key => merged[key] for key in keys(merged)),
            "splatted pairs" => () -> Dict(merged...),
        )
        for (name, materialize) in conversions
            @testset "$name" begin
                limited_again = bboptimize(improve_at_step(10_003), materialize(); scalar..., MaxSteps = 10_050)
                @test BlackBoxOptim.iterations(limited_again) == 10_001
            end
        end
    end

    @testset "Worker observes improvement inside a population" begin
        # One setup evaluation, then four candidates per step. Only candidate
        # two improves on step four. Later generations tie the new best.
        scores = RemoteChannel(() -> Channel{Float64}(64))
        for call in 1:64
            put!(scores, call == 15 || call >= 18 ? 1.0 : 2.0)
        end
        close(scores)
        result = bboptimize(
            take! ∘ Returns(scores); Method = :dxnes, lambda = 4,
            Workers = [first(workers())], NumDimensions = 2, TraceMode = :silent,
            MaxSteps = 10, MaxStepsWithoutProgress = 3
        )
        @test BlackBoxOptim.stop_reason(result) == "No progress for 3 iterations"
        @test BlackBoxOptim.iterations(result) == 7
        @test best_fitness(result) == 1.0
    end

    @testset "Improvement within a generating-set step" begin
        calls = 0
        score(x) = (calls += 1) == 15 ? 1.0 : NaN
        # Two setup evaluations, then twelve directions per step. The archive
        # fills with missing scores before the first direction of step two.
        res = bboptimize(
            score; NumDimensions = 6, Method = :generating_set_search,
            MaxSteps = 10, MaxStepsWithoutProgress = 2, TraceMode = :silent
        )
        @test BlackBoxOptim.stop_reason(res) == "No progress for 2 iterations"
        @test BlackBoxOptim.iterations(res) == 4
        @test isnan(best_fitness(res))
    end

    @testset "Resume retains an unarchived incumbent" begin
        calls = -1 # The first call validates the objective during bbsetup.
        score(x) = (calls += 1) == 1 ? NaN : (calls == 2 ? 1.0 : 2.0)
        ctrl = bbsetup(score; options..., ArchiveCapacity = 1, MaxSteps = 2, MaxStepsWithoutProgress = 2)
        first_run = bboptimize(ctrl)
        @test BlackBoxOptim.iterations(first_run) == 3
        @test isnan(best_fitness(first_run))

        checkpoint = IOBuffer()
        serialize(checkpoint, ctrl)
        restored = deserialize(seekstart(checkpoint))
        for continued in (ctrl, restored)
            res = bboptimize(continued; MaxSteps = 12)
            @test BlackBoxOptim.stop_reason(res) == "No progress for 2 iterations"
            @test BlackBoxOptim.iterations(res) == 2
            @test isnan(best_fitness(res))
        end
    end
end

@testset "MaxStepsWithoutProgress (epsilon box)" begin
    ctrl = bbsetup(
        x -> (2.0, 2.0); NumDimensions = 2, Method = :borg_moea,
        FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true), MaxSteps = 1, TraceMode = :silent
    )
    run = BlackBoxOptim.OptRunController(BlackBoxOptim.optimizer(ctrl), problem(ctrl), ctrl.parameters)
    @test run.max_steps_without_progress == 10_000
    archive = BlackBoxOptim.evaluator(run).archive
    for _ in 1:10_001
        BlackBoxOptim.add_candidate!(archive, (2.0, 2.0), [0.0, 0.0])
    end
    @test BlackBoxOptim.check_stop_condition(run) == ""
    BlackBoxOptim.add_candidate!(archive, (2.0, 2.0), [0.0, 0.0])
    @test BlackBoxOptim.check_stop_condition(run) == "No epsilon-progress for more than 10000 iterations"
    @test parameters(bboptimize(ctrl))[:MaxStepsWithoutProgress] == 10_000
end
