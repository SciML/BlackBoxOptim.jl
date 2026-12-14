include("helper.jl")

@testset "BorgMOEA" begin
    @testset "Schaffer1" begin
        res = bboptimize(
            BlackBoxOptim.Schaffer1Family; Method = :borg_moea,
            FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
            SearchRange = (-10.0, 10.0), NumDimensions = 2, ϵ = 0.01,
            MaxSteps = 5000, TraceMode = :silent
        )
        @test BlackBoxOptim.IGD(
            BlackBoxOptim.Schaffer1Family.opt_value, pareto_frontier(res),
            fitness_scheme(res), Val{length(best_candidate(res))}
        ) < 0.05

        # This freezes testing on Julia 1.6 on MacOS (not tested on Win or Linux yet).
        # Skip this for now so we can make a release with updated dependencies.
        #@testset "using MultithreadEvaluator" begin
        #    if Threads.nthreads() > 1
        #        opt = bbsetup(BlackBoxOptim.Schaffer1Family; Method=:borg_moea,
        #                      FitnessScheme=ParetoFitnessScheme{2}(is_minimizing=true),
        #                      SearchRange=(-10.0, 10.0), NumDimensions=2, ϵ=0.01,
        #                      MaxSteps=5000, TraceMode=:verbose, TraceInterval=1.0, NThreads=Threads.nthreads()-1)
        #        res = bboptimize(opt)
        #        @test isa(BlackBoxOptim.evaluator(lastrun(opt)), BlackBoxOptim.MultithreadEvaluator)
        #        @test BlackBoxOptim.IGD(BlackBoxOptim.Schaffer1Family.opt_value, pareto_frontier(res),
        #                   fitness_scheme(res), Val{length(best_candidate(res))}) < 0.05
        #    else
        #        @warn "BorgMOEA MultithreadEvaluator tests require >1 threads, $(Threads.nthreads()) found, use JULIA_NUM_THREADS"
        #        @test_skip Threads.nthreads() > 1
        #    end
        #end
    end

    @testset "CEC09_UP8" begin
        res = bboptimize(
            BlackBoxOptim.CEC09_Unconstrained_Set[8]; Method = :borg_moea,
            NumDimensions = 4, ϵ = 0.025,
            MaxSteps = 50000, TraceMode = :silent
        )
        @test BlackBoxOptim.IGD(
            BlackBoxOptim.CEC09_Unconstrained_Set[8].opt_value, pareto_frontier(res),
            fitness_scheme(res), Val{length(best_candidate(res))}
        ) < 0.13
    end
    @testset "MaxRestarts option" begin
        res = bboptimize(
            BlackBoxOptim.Schaffer1Family; Method = :borg_moea,
            FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
            SearchRange = (-10.0, 10.0), NumDimensions = 2, ϵ = 0.01,
            MaxRestarts = 3, MaxSteps = 100000, TraceMode = :silent
        )
        @test BlackBoxOptim.general_stop_reason(res) == "Max number of restarts (3) reached"
    end
    @testset "MaxRestarts boundary" begin
        objective(x) = (1.0, 1.0)
        options = (
            Method = :borg_moea, NumDimensions = 2,
            FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
            MaxSteps = 6, RestartCheckPeriod = 1, TraceMode = :silent,
        )

        @testset "Exhausted restart budget" begin
            ctrl = bbsetup(objective; options..., MaxRestarts = 1)
            first_run = bboptimize(ctrl)
            @test BlackBoxOptim.stop_reason(first_run) == "Max number of restarts (1) reached"
            @test ctrl.optimizer.n_restarts == 1

            resumed_run = bboptimize(ctrl)
            @test BlackBoxOptim.stop_reason(resumed_run) == BlackBoxOptim.stop_reason(first_run)
            @test ctrl.optimizer.n_restarts == 1
            @test BlackBoxOptim.f_calls(resumed_run) == BlackBoxOptim.f_calls(first_run)
            @test BlackBoxOptim.iterations(resumed_run) == 0
        end

        @testset "Zero restart budget" begin
            ctrl = bbsetup(objective; options..., MaxRestarts = 0, PopulationSize = 50)
            result = bboptimize(ctrl)
            @test BlackBoxOptim.stop_reason(result) == "Max number of restarts (0) reached"
            @test ctrl.optimizer.n_restarts == 0
            @test BlackBoxOptim.iterations(result) == 0
            @test BlackBoxOptim.f_calls(result) == 50
            @test !isempty(pareto_frontier(result))
            @test best_fitness(result) == (1.0, 1.0)
        end

        @test_throws ArgumentError bbsetup(objective; options..., MaxRestarts = -1)
    end
end
