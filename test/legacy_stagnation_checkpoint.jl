using BlackBoxOptim
using Serialization: deserialize, serialize
using Test

# Run `write` with the base project, then `check` with the project under test.
constant_score(x) = 3.0

const PARAMETER_LAYOUTS = ("original", "merged", "merged defaults", "flattened")

function checkpoint_controller()
    ctrl = bbsetup(constant_score; NumDimensions = 2, Method = :random_search, MaxSteps = 1, TraceMode = :silent)
    bboptimize(ctrl)
    return ctrl
end

function write_checkpoints(directory)
    mkpath(directory)
    result = bboptimize(checkpoint_controller(); MaxSteps = 10_050)
    serialize(joinpath(directory, "saved-result-parameters"), flatten(parameters(result)))
    for layout in PARAMETER_LAYOUTS
        ctrl = checkpoint_controller()
        ctrl.parameters[:MaxSteps] = 10_050
        if layout == "merged"
            ctrl.parameters = merge(ctrl.parameters, Dict{Symbol, Any}(:TraceMode => :silent))
        elseif layout == "merged defaults"
            ctrl.parameters = merge(checkpoint_controller().parameters, ctrl.parameters)
        elseif layout == "flattened"
            ctrl.parameters = ParamsDictChain(flatten(ctrl.parameters))
        end
        @assert ctrl.parameters[:MaxStepsWithoutProgress] == 10_000
        serialize(joinpath(directory, layout), ctrl)
    end

    ctrl = checkpoint_controller()
    archive = BlackBoxOptim.evaluator(lastrun(ctrl)).archive
    empty!(archive.candidates)
    empty!(archive.fitness_history)
    for (i, score) in enumerate((4.0, 2.0, NaN))
        BlackBoxOptim.add_candidate!(archive, score, [0.0, Float64(i)])
    end
    @assert isequal(map(BlackBoxOptim.fitness, archive.candidates), [NaN, 2.0, 4.0])
    ctrl.parameters[:MaxSteps] = 10
    return serialize(joinpath(directory, "mixed-archive"), ctrl)
end

function check_checkpoints(directory)
    @testset "Base checkpoints" begin
        @testset "Saved result parameters through the public API" begin
            saved = deserialize(joinpath(directory, "saved-result-parameters"))
            calls = 0
            score(x) = (calls += 1) >= 10_004 ? 1.0 : 2.0
            res = bboptimize(score, saved)
            @test BlackBoxOptim.iterations(res) == 10_051
            @test best_fitness(res) == 1.0
        end

        for layout in PARAMETER_LAYOUTS
            @testset "$layout parameters" begin
                ctrl = deserialize(joinpath(directory, layout))
                result = bboptimize(ctrl)
                @test BlackBoxOptim.stop_reason(result) == "Max number of steps (10050) reached"
                @test BlackBoxOptim.iterations(result) == 10_051
                @test best_fitness(result) == 3.0
            end
        end

        @testset "Mixed archive" begin
            ctrl = deserialize(joinpath(directory, "mixed-archive"))
            result = bboptimize(ctrl)
            @test BlackBoxOptim.stop_reason(result) == "Max number of steps (10) reached"
            @test BlackBoxOptim.iterations(result) == 11
            @test isnan(best_fitness(result))
        end
    end
    return nothing
end

mode, directory = ARGS
if mode == "write"
    write_checkpoints(directory)
elseif mode == "check"
    check_checkpoints(directory)
else
    error("Expected write or check")
end
