include("helper.jl")
using Random

struct BorgTestPopulation{F} <: BlackBoxOptim.PopulationWithFitness{F}
    storage::FitPopulation{F}
    resized_to::Vector{Int}
end

function Base.getproperty(pop::BorgTestPopulation, property::Symbol)
    if property === :fitness || property === :nafitness
        return getproperty(pop.storage, property)
    end
    return getfield(pop, property)
end

BlackBoxOptim.popsize(pop::BorgTestPopulation) = BlackBoxOptim.popsize(pop.storage)
BlackBoxOptim.numdims(pop::BorgTestPopulation) = BlackBoxOptim.numdims(pop.storage)
BlackBoxOptim.transient_range(pop::BorgTestPopulation) = BlackBoxOptim.transient_range(pop.storage)
BlackBoxOptim.fitness(pop::BorgTestPopulation, ix::Int) = BlackBoxOptim.fitness(pop.storage, ix)
BlackBoxOptim.viewer(pop::BorgTestPopulation, ix) = BlackBoxOptim.viewer(pop.storage, ix)
Base.getindex(pop::BorgTestPopulation, row, col) = pop.storage[row, col]

Base.setindex!(pop::BorgTestPopulation, member::BlackBoxOptim.FrontierIndividual, ix::Int) =
    setindex!(pop.storage, member, ix)

function Base.resize!(pop::BorgTestPopulation, size::Integer)
    push!(pop.resized_to, size)
    resize!(pop.storage, size)
    return nothing
end

BlackBoxOptim.acquire_candi(pop::BorgTestPopulation, ix::Int) = BlackBoxOptim.acquire_candi(pop.storage, ix)
BlackBoxOptim.acquire_candis(pop::BorgTestPopulation, count::Int) = BlackBoxOptim.acquire_candis(pop.storage, count)
BlackBoxOptim.reset_fitness!(candi::BlackBoxOptim.Candidate, pop::BorgTestPopulation) =
    BlackBoxOptim.reset_fitness!(candi, pop.storage)
BlackBoxOptim.accept_candi!(pop::BorgTestPopulation, candi::BlackBoxOptim.Candidate) =
    BlackBoxOptim.accept_candi!(pop.storage, candi)
BlackBoxOptim.release_candi(pop::BorgTestPopulation, candi::BlackBoxOptim.Candidate) =
    BlackBoxOptim.release_candi(pop.storage, candi)

function restart_test_setup(cap; kwargs...)
    calls = Int[]
    ctrl = nothing
    function objective(_)
        ctrl === nothing || push!(calls, ctrl.optimizer.last_restart)
        return (0.0, 0.0)
    end
    ctrl = bbsetup(
        objective; Method = :borg_moea, FitnessScheme = ParetoFitnessScheme{2}(), SearchRange = (-1.0, 1.0),
        NumDimensions = 2, PopulationSize = 10, RestartCheckPeriod = 1, MaxStepsWithoutEpsProgress = 0,
        MaxRestarts = cap, MaxSteps = 10, TraceMode = :silent, kwargs...
    )
    # Use a crossover that produces one child so the evaluation counts are deterministic.
    weights = zeros(length(ctrl.optimizer.recombinate))
    weights[1] = 1.0
    ctrl.optimizer.recombinate_distr = BlackBoxOptim.Categorical(weights)
    return ctrl, calls
end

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
        @testset "Restart cap boundaries" begin
            for (cap, expected_by_step) in ((0, [10]), (3, [20, 10, 9]))
                @testset "Cap $cap" begin
                    evaluations_by_step = Int[]
                    ctrl, calls = restart_test_setup(
                        cap; CallbackInterval = 0.0,
                        CallbackFunction = run -> push!(evaluations_by_step, BlackBoxOptim.num_func_evals(run))
                    )
                    alg = ctrl.optimizer
                    result = bboptimize(ctrl)
                    reason = "Max number of restarts ($cap) reached"
                    @test BlackBoxOptim.general_stop_reason(result) == reason
                    @test BlackBoxOptim.iterations(result) == alg.n_steps == length(expected_by_step)
                    @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == cap
                    @test diff([0; evaluations_by_step]) == expected_by_step
                    @test BlackBoxOptim.f_calls(result) == length(calls) == sum(expected_by_step)
                    @test all(<(cap), calls) || (cap == 0 && all(iszero, calls))
                    resumed = bboptimize(ctrl)
                    @test BlackBoxOptim.general_stop_reason(resumed) == reason
                    @test BlackBoxOptim.iterations(resumed) == 0
                    @test alg.n_steps == length(expected_by_step)
                    @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == cap
                    @test BlackBoxOptim.f_calls(resumed) == length(calls) == sum(expected_by_step)
                end
            end
        end

        @testset "Budget precedence" begin
            for (budget, reason) in (
                    ((; MaxSteps = 2), "Max number of steps (2) reached"),
                    ((; MaxFuncEvals = 35), "Max number of function evaluations (35) reached"),
                )
                ctrl, _ = restart_test_setup(3; budget...)
                result = bboptimize(ctrl)
                @test BlackBoxOptim.iterations(result) == ctrl.optimizer.n_restarts == 3
                @test BlackBoxOptim.general_stop_reason(result) == reason
            end
        end

        @testset "Custom population" begin
            for (cap, expected_resizes, expected_calls) in (
                    (nothing, [12, 12], 34), (0, Int[], 9), (1, [12], 20),
                )
                @testset "Cap $cap" begin
                    points = zeros(2, 11)
                    points[:, 1] .= -0.5
                    scheme = EpsBoxDominanceFitnessScheme{2}(0.1)
                    storage = FitPopulation(scheme, points; ntransient = 1)
                    if cap !== nothing
                        storage.fitness[1] = convert(IndexedTupleFitness, (0.0, 0.0), scheme)
                    end
                    pop = BorgTestPopulation(storage, Int[])
                    ctrl, calls = restart_test_setup(cap; Population = pop, PopulationSize = 12, MaxSteps = 1)
                    result = bboptimize(ctrl)
                    @test ctrl.optimizer.population === pop
                    @test pop.resized_to == expected_resizes
                    @test BlackBoxOptim.f_calls(result) == length(calls) == expected_calls
                    @test [(params(point), fitness(point)) for point in pareto_frontier(result)] ==
                        [([-0.5, -0.5], (0.0, 0.0))]
                end
            end
        end

        @testset "Raw tuple cache" begin
            for (cap, period, expected_calls) in ((0, 1, 0), (1, 1, 9), (1, 2, 10))
                points = zeros(2, 11)
                pop = FitPopulation(points, (NaN, NaN), fill((0.0, 0.0), 11); ntransient = 1)
                ctrl, calls = restart_test_setup(cap; Population = pop, RestartCheckPeriod = period)
                result = bboptimize(ctrl)
                @test BlackBoxOptim.f_calls(result) == length(calls) == expected_calls
                @test fitness.(pareto_frontier(result)) == [(0.0, 0.0)]
            end
        end

        @testset "Option validation" begin
            for cap in (-1, 1.5, big(typemax(Int)) + 1)
                @test_throws ArgumentError restart_test_setup(cap)
            end
            for cap in (0, 3), opts in ((; NThreads = 1), (; Workers = [1]))
                @test_throws ArgumentError restart_test_setup(cap; opts...)
            end
        end
    end
end
