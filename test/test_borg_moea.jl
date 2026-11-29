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
        function restart_test_setup(max_restarts; objective = _ -> (0.0, 0.0), kwargs...)
            evaluation_restarts = Int[]
            ctrl = nothing
            function tracked_objective(x)
                if ctrl !== nothing
                    push!(evaluation_restarts, ctrl.optimizer.n_restarts)
                end
                return objective(x)
            end
            ctrl = bbsetup(
                tracked_objective; Method = :borg_moea, FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
                SearchRange = (-1.0, 1.0), NumDimensions = 2, PopulationSize = 10,
                RestartCheckPeriod = 1, MaxStepsWithoutEpsProgress = 0,
                MaxRestarts = max_restarts, MaxSteps = 10, TraceMode = :silent, kwargs...
            )
            return ctrl, evaluation_restarts
        end

        @testset "Serial evaluator required" begin
            expected = ArgumentError("MaxRestarts requires serial evaluation (set NThreads=0 and leave Workers empty)")
            for cap in (0, 3), evaluator_options in ((; NThreads = 1), (; Workers = [1]))
                @test_throws expected bboptimize(first(restart_test_setup(cap; evaluator_options...)))
            end
        end

        @testset "Zero restarts" begin
            initial_population = fill(0.875, 2, 11)
            initial_population[:, 2] = [-0.5, 0.75]
            initial_population[:, 3] = [0.75, -0.5]
            initial_population[:, end] .= 0.0 # Reserved transient candidate.
            ctrl, evaluation_restarts = restart_test_setup(
                0; Population = initial_population, objective = x -> (x[1]^2, x[2]^2)
            )
            alg = ctrl.optimizer
            res = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(res) == "Max number of restarts (0) reached"
            @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == 0
            @test BlackBoxOptim.iterations(res) == 1
            @test BlackBoxOptim.f_calls(res) == length(evaluation_restarts) == 10
            frontier = sort!([(Tuple(params(point)), fitness(point)) for point in pareto_frontier(res)])
            @test frontier == [((-0.5, 0.75), (0.25, 0.5625)), ((0.75, -0.5), (0.5625, 0.25))]
        end

        @testset "Final restart and continuation" begin
            ctrl, evaluation_restarts = restart_test_setup(3)
            alg = ctrl.optimizer
            res = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(res) == "Max number of restarts (3) reached"
            @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == 3
            @test alg.n_steps == alg.last_restart == BlackBoxOptim.iterations(res) == 3
            @test count(>=(3), evaluation_restarts) == 0
            calls = length(evaluation_restarts)

            resumed = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(resumed) == "Max number of restarts (3) reached"
            @test BlackBoxOptim.iterations(resumed) == 0
            @test alg.n_steps == 3
            @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == 3
            @test BlackBoxOptim.f_calls(resumed) == BlackBoxOptim.f_calls(res)
            @test length(evaluation_restarts) == calls
        end

        @testset "Budget precedence" begin
            for (budget, stop_reason) in (
                    ((; MaxSteps = 2), "Max number of steps (2) reached"),
                    ((; MaxFuncEvals = 33), "Max number of function evaluations (33) reached"),
                )
                ctrl, _ = restart_test_setup(3; budget...)
                res = bboptimize(ctrl)
                @test BlackBoxOptim.iterations(res) == 3
                @test ctrl.optimizer.n_restarts == 3
                @test BlackBoxOptim.general_stop_reason(res) == stop_reason
            end
        end
    end
end
