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
end
