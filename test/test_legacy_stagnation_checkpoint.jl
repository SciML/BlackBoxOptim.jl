using Test

@testset "Read optimization checkpoints written by the base revision" begin
    base = get(ENV, "BLACKBOXOPTIM_CHECKPOINT_BASE", "")
    if isempty(base)
        @info "Set BLACKBOXOPTIM_CHECKPOINT_BASE to an instantiated base checkout to run the checkpoint compatibility test."
        @test_skip !isempty(base)
    else
        # Use the same Julia executable and fresh fixtures for both revisions.
        @test isfile(joinpath(base, "Project.toml"))
        script = joinpath(@__DIR__, "legacy_stagnation_checkpoint.jl")
        head = dirname(Base.active_project())
        mktempdir() do directory
            run(`$(Base.julia_cmd()) --startup-file=no --project=$base $script write $directory`)
            reader = `$(Base.julia_cmd()) --startup-file=no --project=$head $script check $directory`
            @test success(pipeline(reader; stdout, stderr))
        end
    end
end
