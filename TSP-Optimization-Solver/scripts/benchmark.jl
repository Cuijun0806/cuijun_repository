using Random
using Statistics
using SHA
using TOML
include(joinpath(@__DIR__, "..", "src", "TSPSolver.jl"))
using .TSPSolver

function benchmark(output; cities=30, budget=5000, seeds=0:9)
    mkpath(output)
    coordinates = rand(MersenneTwister(2026), cities, 2)
    distances = euclidean_distances(coordinates)
    # Compile every algorithm before measuring independent runs.
    for algorithm in (:ga, :pso, :sa)
        solve_tsp(distances; algorithm, max_evaluations=100)
    end
    records = []
    open(joinpath(output, "runs.csv"), "w") do runs
        println(runs, "algorithm,seed,distance,evaluations,seconds")
        open(joinpath(output, "convergence.csv"), "w") do curves
            println(curves, "algorithm,seed,evaluation,best_distance")
            for algorithm in (:ga, :pso, :sa), seed in seeds
                result = solve_tsp(distances; algorithm, seed, max_evaluations=budget,
                                   temperature=1.0, cooling=0.9995)
                push!(records, result)
                println(runs, "$(algorithm),$(seed),$(result.distance),$(result.evaluations),$(result.elapsed_seconds)")
                for (evaluation, value) in enumerate(result.convergence)
                    # Keep the first and every 100th evaluation for compact plots.
                    if evaluation == 1 || evaluation % 100 == 0 || evaluation == budget
                        println(curves, "$(algorithm),$(seed),$(evaluation),$(value)")
                    end
                end
            end
        end
    end
    open(joinpath(output, "summary.csv"), "w") do file
        println(file, "algorithm,mean_distance,std_distance,best_distance,mean_seconds")
        for algorithm in (:ga, :pso, :sa)
            selected = filter(r -> r.algorithm == algorithm, records)
            values = [r.distance for r in selected]
            seconds = [r.elapsed_seconds for r in selected]
            println(file, "$(algorithm),$(mean(values)),$(std(values)),$(minimum(values)),$(mean(seconds))")
        end
    end
    config = Dict("dataset" => "seeded uniform Euclidean points, not historical cities",
                  "cities" => cities, "coordinate_seed" => 2026, "seeds" => collect(seeds),
                  "objective_evaluations" => budget, "julia" => string(VERSION),
                  "population" => 50, "sa_temperature" => 1.0, "sa_cooling" => 0.9995,
                  "core_sha256" => bytes2hex(sha256(read(joinpath(@__DIR__, "..", "src", "TSPSolver.jl")))),
                  "limitations" => ["No certified optimum", "One synthetic instance",
                                     "Warmup excluded, hardware-specific timing",
                                     "Equal objective calls do not imply equal runtime"])
    open(joinpath(output, "manifest.toml"), "w") do file
        TOML.print(file, config)
    end
    println(read(joinpath(output, "summary.csv"), String))
    return records
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("Usage: benchmark.jl OUTPUT_DIRECTORY")
    benchmark(ARGS[1])
end
