include("helper.jl")
using Random

struct BorgTestPopulation{F} <: BlackBoxOptim.PopulationWithFitness{F}
    storage::FitPopulation{F}
    archive_slots::Vector{Int}
    resized_to::Vector{Int}
    return_self_on_resize::Bool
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

function Base.setindex!(pop::BorgTestPopulation, member::BlackBoxOptim.FrontierIndividual, ix::Int)
    push!(pop.archive_slots, ix)
    pop.storage[ix] = member
    return pop
end

function Base.resize!(pop::BorgTestPopulation, size::Integer)
    push!(pop.resized_to, size)
    resize!(pop.storage, size)
    return pop.return_self_on_resize ? pop : nothing
end

BlackBoxOptim.acquire_candi(pop::BorgTestPopulation, ix::Int) = BlackBoxOptim.acquire_candi(pop.storage, ix)
BlackBoxOptim.acquire_candis(pop::BorgTestPopulation, count::Int) = BlackBoxOptim.acquire_candis(pop.storage, count)
BlackBoxOptim.reset_fitness!(candi::BlackBoxOptim.Candidate, pop::BorgTestPopulation) =
    BlackBoxOptim.reset_fitness!(candi, pop.storage)
BlackBoxOptim.accept_candi!(pop::BorgTestPopulation, candi::BlackBoxOptim.Candidate) =
    BlackBoxOptim.accept_candi!(pop.storage, candi)
BlackBoxOptim.release_candi(pop::BorgTestPopulation, candi::BlackBoxOptim.Candidate) =
    BlackBoxOptim.release_candi(pop.storage, candi)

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

    @testset "Uncapped Borg with a custom population" begin
        for (name, restart_period, return_self, expected_resizes, expected_evaluations) in (
                ("Recombination", 1000, true, Int[], 12),
                ("Restart", 1, true, [12, 12], 34),
                ("Restart with resize! returning nothing", 1, false, [12, 12], 34),
            )
            @testset "$name" begin
                initial = zeros(2, 11)
                initial[:, 1] .= -0.5
                scheme = EpsBoxDominanceFitnessScheme{2}(0.1)
                storage = FitPopulation(scheme, initial; ntransient = 1)
                pop = BorgTestPopulation(storage, Int[], Int[], return_self)
                ctrl = bbsetup(
                    _ -> (0.0, 0.0); Method = :borg_moea, Population = pop, PopulationSize = 12,
                    FitnessScheme = ParetoFitnessScheme{2}(), SearchRange = (-1.0, 1.0), NumDimensions = 2,
                    MaxSteps = 1, RestartCheckPeriod = restart_period, MaxStepsWithoutEpsProgress = 0,
                    TraceMode = :silent
                )
                alg = ctrl.optimizer
                # Use the one-child differential evolution crossover for a fixed evaluation count.
                weights = zeros(length(alg.recombinate))
                weights[1] = 1.0
                alg.recombinate_distr = BlackBoxOptim.Categorical(weights)
                result = bboptimize(ctrl)

                @test alg.population === pop
                @test pop.resized_to == expected_resizes
                parent_slot = first(BlackBoxOptim.transient_range(pop))
                @test pop.archive_slots == (isempty(expected_resizes) ? fill(parent_slot, 2) : [1, parent_slot, 1, parent_slot])
                @test BlackBoxOptim.f_calls(result) == expected_evaluations
                @test [(params(point), fitness(point)) for point in pareto_frontier(result)] ==
                    [([-0.5, -0.5], (0.0, 0.0))]
            end
        end
    end

    @testset "MaxRestarts option" begin
        function restart_test_setup(max_restarts; objective = _ -> (0.0, 0.0), kwargs...)
            evaluation_restart_steps = Int[]
            ctrl = nothing
            function tracked_objective(x)
                if ctrl !== nothing
                    push!(evaluation_restart_steps, ctrl.optimizer.last_restart)
                end
                return objective(x)
            end
            ctrl = bbsetup(
                tracked_objective; Method = :borg_moea, FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true),
                SearchRange = (-1.0, 1.0), NumDimensions = 2, PopulationSize = 10,
                RestartCheckPeriod = 1, MaxStepsWithoutEpsProgress = 0,
                MaxRestarts = max_restarts, MaxSteps = 10, TraceMode = :silent, kwargs...
            )
            return ctrl, evaluation_restart_steps
        end

        @testset "Interrupted cached initialization" begin
            objective(x) = (x[1], x[2])
            scheme = EpsBoxDominanceFitnessScheme{2}(0.1)
            individuals = [0.25 0.75 0.0; 0.75 0.25 0.0]
            cached = [convert(IndexedTupleFitness, objective(x), scheme) for x in eachcol(individuals)]
            supplied = FitPopulation(individuals, nafitness(scheme), cached; ntransient = 1)
            interrupt = true
            function aggregator(fit)
                if interrupt && fit == (0.75, 0.25)
                    interrupt = false
                    throw(InterruptException())
                end
                return sum(fit)
            end
            ctrl, _ = restart_test_setup(
                0; Population = supplied, objective,
                FitnessScheme = ParetoFitnessScheme{2}(is_minimizing = true, aggregator = aggregator)
            )
            archive = BlackBoxOptim.archive(ctrl.optimizer)
            interrupted = bboptimize(ctrl)
            @test BlackBoxOptim.isinterrupted(interrupted)
            @test BlackBoxOptim.f_calls(interrupted) == 0
            @test archive.num_candidates == 1
            @test fitness.(pareto_frontier(interrupted)) == [(0.25, 0.75)]

            resumed = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(resumed) == "Max number of restarts (0) reached"
            @test BlackBoxOptim.f_calls(resumed) == 0
            @test BlackBoxOptim.archive(ctrl.optimizer).num_candidates == 2
            @test sort!(fitness.(pareto_frontier(resumed))) == [(0.25, 0.75), (0.75, 0.25)]
        end

        # The replacement must land in an already seeded slot.
        replacement_seed = 1234
        Random.seed!(replacement_seed)
        replaced_slot = rand(1:10)
        while replaced_slot == 10
            replacement_seed += 1
            Random.seed!(replacement_seed)
            replaced_slot = rand(1:10)
        end

        @testset "Interrupted aggregation of an initial evaluation" begin
            x0 = [-1.0, -1.0]
            function replace_pending!(ctrl)
                ctrl.optimizer.population[replaced_slot] = x0
                return bboptimize(ctrl)
            end
            with_x0(ctrl) = bboptimize(ctrl, x0)
            for (name, pending_slot, resume, expected_calls, expected_front) in (
                    ("Resume", 2, bboptimize, 10, [(1.0, 1.0)]),
                    ("Replace pending slot", replaced_slot, with_x0, 11, [(2.0, 2.0)]),
                    ("Edit pending population entry", replaced_slot, replace_pending!, 11, [(2.0, 2.0)]),
                    ("Replace earlier slot", 10, with_x0, 11, [(1.0, 1.0)]),
                )
                @testset "$name" begin
                    individuals = zeros(2, 11)
                    individuals[:, pending_slot] .= 0.5
                    pending_calls = 0
                    function objective(x)
                        if x[1] == 0.5
                            pending_calls += 1
                            return pending_calls == 1 ? (1.0, 1.0) : (-1.0, -1.0)
                        end
                        return (2.0, 2.0)
                    end
                    interrupt = true
                    function aggregator(fit)
                        if interrupt && fit == (1.0, 1.0)
                            interrupt = false
                            throw(InterruptException())
                        end
                        return sum(fit)
                    end
                    ctrl, calls = restart_test_setup(
                        0; Population = individuals, objective,
                        FitnessScheme = ParetoFitnessScheme{2}(aggregator = aggregator)
                    )
                    interrupted = bboptimize(ctrl)
                    @test BlackBoxOptim.isinterrupted(interrupted)
                    @test BlackBoxOptim.f_calls(interrupted) == length(calls) == pending_slot

                    Random.seed!(replacement_seed)
                    resumed = resume(ctrl)
                    @test BlackBoxOptim.f_calls(resumed) == length(calls) == expected_calls
                    @test pending_calls == 1
                    @test fitness.(pareto_frontier(resumed)) == expected_front
                end
            end
        end

        @testset "Interruption before the first archive entry" begin
            ctrl = nothing
            interrupt = true
            function objective(_)
                if ctrl !== nothing && interrupt
                    interrupt = false
                    throw(InterruptException())
                end
                return (1.0, 1.0)
            end
            ctrl, _ = restart_test_setup(0; objective)
            interrupted = bboptimize(ctrl)
            @test BlackBoxOptim.isinterrupted(interrupted)
            @test BlackBoxOptim.f_calls(interrupted) == 0
            @test isnothing(best_candidate(interrupted))
            @test isempty(pareto_frontier(interrupted))
            @test numdims(interrupted) == 2
            resumed = bboptimize(ctrl)
            @test BlackBoxOptim.f_calls(resumed) == 10
            @test fitness.(pareto_frontier(resumed)) == [(1.0, 1.0)]
        end

        @testset "Starting point after interrupted initialization" begin
            @test replaced_slot < 10
            individuals = fill(0.5, 2, 11)
            individuals[:, replaced_slot] .= -1.0
            objective_calls = 0
            ctrl = nothing
            function objective(x)
                if ctrl !== nothing
                    objective_calls += 1
                    objective_calls == 10 && throw(InterruptException())
                end
                return (x[1], x[2])
            end
            ctrl, _ = restart_test_setup(0; Population = individuals, objective)
            interrupted = bboptimize(ctrl)
            @test BlackBoxOptim.isinterrupted(interrupted)
            @test BlackBoxOptim.f_calls(interrupted) == 9
            @test best_fitness(interrupted) == (-1.0, -1.0)

            Random.seed!(replacement_seed)
            x0 = [-0.5, -0.5]
            resumed = bboptimize(ctrl, x0)
            @test ctrl.optimizer.population[replaced_slot] == x0
            @test BlackBoxOptim.general_stop_reason(resumed) == "Max number of restarts (0) reached"
            @test BlackBoxOptim.f_calls(resumed) == 11
            @test BlackBoxOptim.archive(ctrl.optimizer).num_candidates == 10
            @test best_candidate(resumed) == x0
            @test fitness.(pareto_frontier(resumed)) == [(-0.5, -0.5)]
        end

        @testset "Edit an archived slot after interrupted initialization" begin
            for (name, replace!) in (
                    ("Population setter", (pop, x) -> (pop[1] = x)),
                    ("Population view", (pop, x) -> (BlackBoxOptim.viewer(pop, 1) .= x)),
                )
                @testset "$name" begin
                    initial = fill(0.5, 2, 11)
                    initial[:, 1] = [-1.0, 0.5]
                    ctrl = nothing
                    interrupted_once = false
                    completed = Vector{Float64}[]
                    function objective(x)
                        if ctrl !== nothing
                            if !interrupted_once && length(completed) == 1
                                interrupted_once = true
                                throw(InterruptException())
                            end
                            push!(completed, copy(x))
                        end
                        return (x[1], x[1])
                    end
                    ctrl, _ = restart_test_setup(0; Population = initial, objective)
                    interrupted = bboptimize(ctrl)
                    @test BlackBoxOptim.isinterrupted(interrupted)
                    @test best_candidate(interrupted) == [-1.0, 0.5]
                    @test BlackBoxOptim.f_calls(interrupted) == 1

                    replacement = [0.75, 0.75]
                    replace!(ctrl.optimizer.population, replacement)
                    resumed = bboptimize(ctrl)
                    @test BlackBoxOptim.f_calls(resumed) == length(completed) == 11
                    @test count(==(replacement), completed) == 1
                    @test [(params(point), fitness(point)) for point in pareto_frontier(resumed)] ==
                        [([0.5, 0.5], (0.5, 0.5))]
                end
            end
        end

        @testset "Mixed-cache epsilon-box tie" begin
            objective(x) = (x[1], x[2])
            scheme = EpsBoxDominanceFitnessScheme{2}(0.5)
            individuals = [0.125 0.375 0.0; 0.375 0.125 0.0]
            cached = [nafitness(scheme), convert(IndexedTupleFitness, (0.375, 0.125), scheme), nafitness(scheme)]
            supplied = FitPopulation(individuals, nafitness(scheme), cached; ntransient = 1)
            ctrl, _ = restart_test_setup(0; Population = supplied, objective, ϵ = 0.5)
            res = bboptimize(ctrl)
            @test fitness.(pareto_frontier(res)) == [(0.125, 0.375)]
            @test BlackBoxOptim.f_calls(res) == 1
        end

        @testset "Invalid restart caps" begin
            expected = ArgumentError("MaxRestarts must be nothing or a nonnegative integer representable as Int")
            for cap in (-1, 1.5, big(typemax(Int)) + 1)
                @test_throws expected restart_test_setup(cap)
            end
        end

        @testset "Serial evaluator required" begin
            expected = ArgumentError("MaxRestarts requires serial evaluation (set NThreads=0 and leave Workers empty)")
            for cap in (0, 3), evaluator_options in ((; NThreads = 1), (; Workers = [1]))
                @test_throws expected bboptimize(first(restart_test_setup(cap; evaluator_options...)))
            end
        end

        @testset "Zero restarts" begin
            objective(x) = (x[1]^2, x[2]^2)
            initial_population = fill(0.875, 2, 11)
            initial_population[:, 2] = [-0.5, 0.75]
            initial_population[:, 3] = [0.75, -0.5]
            initial_population[:, end] .= 0.0 # Reserved transient candidate.
            # Use different epsilon boxes for the cached values and the result archive.
            cached_scheme = EpsBoxDominanceFitnessScheme{2}(1.0)
            cached = [convert(IndexedTupleFitness, objective(x), cached_scheme) for x in eachcol(initial_population)]
            missing_fitness = nafitness(cached_scheme)
            partial = copy(cached)
            partial[3] = missing_fitness
            for (description, population, expected_evaluations) in (
                    ("Uncached", initial_population, 10),
                    ("Raw tuple cache", FitPopulation(copy(initial_population), (NaN, NaN), objective.(eachcol(initial_population)); ntransient = 1), 0),
                    ("Fully cached", FitPopulation(copy(initial_population), missing_fitness, cached; ntransient = 1), 0),
                    ("Partially cached", FitPopulation(copy(initial_population), missing_fitness, partial; ntransient = 1), 1),
                )
                @testset "$description" begin
                    ctrl, evaluation_restart_steps = restart_test_setup(0; Population = population, objective = objective)
                    alg = ctrl.optimizer
                    res = bboptimize(ctrl)
                    @test BlackBoxOptim.general_stop_reason(res) == "Max number of restarts (0) reached"
                    @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == 0
                    @test BlackBoxOptim.iterations(res) == 1
                    @test BlackBoxOptim.f_calls(res) == length(evaluation_restart_steps) == expected_evaluations
                    frontier = sort!([(Tuple(params(point)), fitness(point)) for point in pareto_frontier(res)])
                    @test frontier == [((-0.5, 0.75), (0.25, 0.5625)), ((0.75, -0.5), (0.5625, 0.25))]
                end
            end
        end

        @testset "Interrupted zero-cap initialization" begin
            calls = 0
            ctrl = nothing
            function objective(_)
                if ctrl !== nothing
                    calls += 1
                    calls == 5 && throw(InterruptException())
                end
                return (0.0, 0.0)
            end
            ctrl, _ = restart_test_setup(0; objective, MaxStepsWithoutProgress = 9)
            archive = BlackBoxOptim.archive(ctrl.optimizer)
            interrupted = bboptimize(ctrl)
            @test BlackBoxOptim.isinterrupted(interrupted)
            @test BlackBoxOptim.f_calls(interrupted) == archive.num_candidates == 4

            resumed = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(resumed) == "Max number of restarts (0) reached"
            @test BlackBoxOptim.f_calls(resumed) == BlackBoxOptim.archive(ctrl.optimizer).num_candidates == 10
        end

        @testset "Positive cap with cached population" begin
            scheme = EpsBoxDominanceFitnessScheme{2}(0.1)
            cached = convert(IndexedTupleFitness, (0.0, 0.0), scheme)
            population = FitPopulation(zeros(2, 11), nafitness(scheme), fill(cached, 11); ntransient = 1)
            ctrl, evaluation_restart_steps = restart_test_setup(1; Population = population)
            res = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(res) == "Max number of restarts (1) reached"
            @test ctrl.optimizer.n_restarts == BlackBoxOptim.archive(ctrl.optimizer).n_restarts == 1
            @test BlackBoxOptim.f_calls(res) == length(evaluation_restart_steps) == 9
            @test best_fitness(res) == (0.0, 0.0)
        end

        @testset "Positive cap with raw tuple cache" begin
            for (name, restart_period, expected_evaluations) in (
                    ("Restart delegates", 1, 9),
                    ("Recombination parent before restart", 2, 10),
                )
                @testset "$name" begin
                    initial = zeros(2, 11)
                    first_point = [-0.5, -0.5]
                    initial[:, 1] = first_point
                    supplied = FitPopulation(initial, (NaN, NaN), fill((0.0, 0.0), 11); ntransient = 1)
                    ctrl, calls = restart_test_setup(1; Population = supplied, RestartCheckPeriod = restart_period, τ = 0.2)
                    alg = ctrl.optimizer
                    # Force the one-child differential evolution crossover for a fixed evaluation count.
                    weights = zeros(length(alg.recombinate))
                    weights[1] = 1.0
                    alg.recombinate_distr = BlackBoxOptim.Categorical(weights)

                    result = bboptimize(ctrl)
                    @test BlackBoxOptim.general_stop_reason(result) == "Max number of restarts (1) reached"
                    @test BlackBoxOptim.iterations(result) == restart_period
                    @test BlackBoxOptim.f_calls(result) == length(calls) == expected_evaluations
                    @test [(params(point), fitness(point)) for point in pareto_frontier(result)] ==
                        [(first_point, (0.0, 0.0))]
                    @test supplied[1] == first_point
                    @test all(==((0.0, 0.0)), supplied.fitness[1:10])
                end
            end
        end

        @testset "Cumulative restart cap and final refill" begin
            evaluations_by_step = Int[]
            ctrl, _ = restart_test_setup(
                3; MaxSteps = 1, CallbackInterval = 0.0,
                CallbackFunction = run -> push!(evaluations_by_step, BlackBoxOptim.num_func_evals(run))
            )
            alg = ctrl.optimizer
            budgeted = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(budgeted) == "Max number of steps (1) reached"
            @test BlackBoxOptim.iterations(budgeted) == 2
            @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == 2

            capped = bboptimize(ctrl; MaxSteps = 10)
            @test BlackBoxOptim.general_stop_reason(capped) == "Max number of restarts (3) reached"
            @test BlackBoxOptim.iterations(capped) == 1
            @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == 3
            # The final refill keeps the sole archive member and evaluates nine mutants.
            @test length(evaluations_by_step) == 3
            @test evaluations_by_step[end] - evaluations_by_step[end - 1] == 9
        end

        @testset "Interrupted final refill" begin
            for interrupt_at in (1, 3)
                @testset "Evaluation $interrupt_at" begin
                    refill_calls = 0
                    ctrl = nothing
                    function objective(_)
                        if ctrl !== nothing && BlackBoxOptim.archive(ctrl.optimizer).n_restarts > 0
                            refill_calls += 1
                            refill_calls == interrupt_at && throw(InterruptException())
                        end
                        return (0.0, 0.0)
                    end
                    ctrl, _ = restart_test_setup(1; objective)
                    alg = ctrl.optimizer
                    interrupted = bboptimize(ctrl)
                    @test BlackBoxOptim.isinterrupted(interrupted)
                    @test BlackBoxOptim.archive(alg).n_restarts == 1
                    @test alg.n_restarts == 0
                    @test refill_calls == interrupt_at
                    @test BlackBoxOptim.f_calls(interrupted) == 10 + interrupt_at - 1

                    resumed = bboptimize(ctrl)
                    @test BlackBoxOptim.general_stop_reason(resumed) == "Max number of restarts (1) reached"
                    @test BlackBoxOptim.archive(alg).n_restarts == 1
                    @test alg.n_restarts == alg.last_restart == BlackBoxOptim.iterations(resumed) == 0
                    @test alg.n_steps == 1
                    @test BlackBoxOptim.f_calls(resumed) == BlackBoxOptim.f_calls(interrupted)
                    @test refill_calls == interrupt_at
                end
            end
        end

        @testset "Interrupted expanding nonfinal refill" begin
            ctrl = nothing
            interrupt = true
            function objective(x)
                if ctrl !== nothing && interrupt && BlackBoxOptim.archive(ctrl.optimizer).n_restarts == 1
                    interrupt = false
                    throw(InterruptException())
                end
                return (x[1], -x[1])
            end
            initial_population = zeros(2, 11)
            initial_population[1, 1:10] .= range(-0.9, 0.9; length = 10)
            populations_by_step = Matrix{Float64}[]
            ctrl, _ = restart_test_setup(
                2; Population = initial_population, RestartCheckPeriod = 2, objective, ϵ = 0.01,
                CallbackInterval = 0.0, CallbackFunction = run -> push!(
                    populations_by_step, copy(BlackBoxOptim.persistent_individuals(run.optimizer.population))
                )
            )
            alg = ctrl.optimizer
            supplied = alg.population
            interrupted = bboptimize(ctrl)
            @test BlackBoxOptim.isinterrupted(interrupted)
            @test BlackBoxOptim.archive(alg).n_restarts == 1
            @test alg.n_restarts == 0
            @test length(populations_by_step) == 1
            @test BlackBoxOptim.persistent_individuals(supplied) == first(populations_by_step)

            resumed = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(resumed) == "Max number of restarts (2) reached"
            @test BlackBoxOptim.iterations(resumed) == 2
            @test BlackBoxOptim.archive(alg).n_restarts == 2
            @test alg.n_restarts == 1
            @test alg.population === supplied
            @test size.(populations_by_step, 2)[1:2] == [10, 10]
            @test size(last(populations_by_step), 2) > 10
            @test all(pop -> all(x -> -1.0 <= x <= 1.0, pop), populations_by_step)
        end

        @testset "Final restart and continuation" begin
            evaluations_by_step = Int[]
            ctrl, evaluation_restart_steps = restart_test_setup(
                3; CallbackInterval = 0.0,
                CallbackFunction = run -> push!(evaluations_by_step, BlackBoxOptim.num_func_evals(run))
            )
            alg = ctrl.optimizer
            res = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(res) == "Max number of restarts (3) reached"
            @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == 3
            @test alg.n_steps == alg.last_restart == BlackBoxOptim.iterations(res) == 3
            # Restarts occur on every step. Step three's refill must finish before its
            # completion can be visible to a subsequent objective call.
            @test count(>=(3), evaluation_restart_steps) == 0
            @test length(evaluations_by_step) == 3
            @test evaluations_by_step[3] - evaluations_by_step[2] == 9
            calls = length(evaluation_restart_steps)

            resumed = bboptimize(ctrl)
            @test BlackBoxOptim.general_stop_reason(resumed) == "Max number of restarts (3) reached"
            @test BlackBoxOptim.iterations(resumed) == 0
            @test alg.n_steps == 3
            @test alg.n_restarts == BlackBoxOptim.archive(alg).n_restarts == 3
            @test BlackBoxOptim.f_calls(resumed) == BlackBoxOptim.f_calls(res)
            @test length(evaluation_restart_steps) == calls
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
