using BlackBoxOptim, JET, SciMLTesting, Test

# ExplicitImports can only check an extension module that actually exists, and an
# extension module only exists once its triggers are loaded. Without these `using`
# lines the ext/ sources are never scanned by QA at all.
using HTTP, JSON, Sockets

# ExplicitImports silently skips an extension that fails to load, so assert the
# extension modules actually exist rather than trusting a green run_qa.
@testset "Extensions loaded" begin
    for ext in (:BlackBoxOptimRealtimePlotServerExt,)
        @test Base.get_extension(BlackBoxOptim, ext) !== nothing
    end
end

@testset "Epsilon-box archive insertion inference" begin
    scheme = EpsBoxDominanceFitnessScheme{2}(0.1)
    archive = EpsBoxArchive(scheme)
    fitness = convert(IndexedTupleFitness, (1.0, 2.0), scheme)
    JET.@test_opt target_modules = (BlackBoxOptim,) BlackBoxOptim.add_candidate!(archive, fitness, [0.0])
end

@testset "sNES update inference" begin
    space = RectSearchSpace(2, (-10.0, 10.0))
    snes = SeparableNESOpt{Float64}(RandomBound(space))
    ranked = BlackBoxOptim.ask(snes)
    JET.@test_opt target_modules = (BlackBoxOptim,) BlackBoxOptim.tell!(snes, ranked)
end

@testset "GSS trial inference" begin
    direction = view(reshape([1.0, 0.0], 2, 1), :, 1)
    JET.@test_opt target_modules = (BlackBoxOptim,) BlackBoxOptim.gss_trial(zeros(2), 0.5, direction)
end

run_qa(
    BlackBoxOptim;
    ei_kwargs = (;
        all_qualified_accesses_are_public = (;
            # Sockets non-public: `localhost` names the loopback address the plot
            # server binds to. Sockets exports `@ip_str` but not `localhost`.
            ignore = (:localhost,),
        ),
        all_explicit_imports_are_public = (;
            ignore = (
                # BlackBoxOptim's own internals, reached from its own extension.
                # ExplicitImports treats an extension as a separate module, so these
                # read as non-public cross-module accesses even though they never
                # leave the package.
                :RealtimePlot, :hasnewdata, :printmsg, :replace_template_param,
            ),
        ),
    ),
)
