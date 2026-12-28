include("helper.jl")

precision_state(rms) = (rms.precisions, rms.diameters)

@testset "Resampling memetic search precision state" begin
    methods = (:resampling_memetic_search, :resampling_inheritance_memetic_search)
    @testset "$method, $(typeof(ratio))" for method in methods, ratio in (0.25, big"0.25")
        fail = Ref(false)
        objective(x) = fail[] ? throw(DomainError(x)) : sum(abs2, x)
        rms = bbsetup(
            objective; Method = method, NumDimensions = 1, SearchRange = (-1.0, 1.0),
            PrecisionRatio = ratio, PrecisionTreshold = 0.25,
        ).optimizer
        precisions, diameters = @inferred precision_state(rms)
        @test precisions isa Vector{typeof(ratio)}
        @test precisions == [0.5]
        @test diameters == [2.0]

        x = [1.0]
        n = BlackBoxOptim.num_evals(rms.evaluator)
        @test BlackBoxOptim.local_search(rms, x, 1.0) == ([0.0], 0.0)
        @test BlackBoxOptim.num_evals(rms.evaluator) == n + 4
        @test rms.precisions == [0.5]

        rms.params[:PrecisionTreshold] = 0.5
        @test BlackBoxOptim.local_search(rms, x, 1.0) === (x, 1.0)
        @test BlackBoxOptim.num_evals(rms.evaluator) == n + 4

        rms.params[:PrecisionTreshold] = 0.25
        fail[] = true
        @test_throws DomainError BlackBoxOptim.local_search(rms, x, 1.0)
    end
end
