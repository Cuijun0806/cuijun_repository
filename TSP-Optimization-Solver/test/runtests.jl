using Test
using Random
include(joinpath(@__DIR__, "..", "src", "TSPSolver.jl"))
using .TSPSolver

@testset "TSP solver" begin
    square = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
    distances = euclidean_distances(square)
    @testset "Distance and validation" begin
        @test route_distance([1, 2, 3, 4], distances) ≈ 4.0 atol=1e-12
        @test_throws ArgumentError route_distance([1, 1, 3, 4], distances)
        @test_throws ArgumentError solve_tsp(ones(3, 4))
        @test_throws ArgumentError solve_tsp([0.0 NaN 1; NaN 0 1; 1 1 0])
        @test_throws ArgumentError solve_tsp(distances; algorithm=:unknown)
        @test_throws ArgumentError solve_tsp(distances; start=0)
        @test_throws ArgumentError solve_tsp(distances; max_evaluations=0)
    end
    @testset "Permutation operators" begin
        rng = MersenneTwister(1)
        for _ in 1:30
            first, second = randperm(rng, 10), randperm(rng, 10)
            @test sort(TSPSolver.ordered_crossover(rng, first, second)) == 1:10
            @test sort(TSPSolver.inverse_mutation(rng, first)) == 1:10
            @test sort(TSPSolver.move_towards(rng, first, second, 0.5)) == 1:10
        end
    end
    @testset "Seed, budget, best route and convergence" begin
        for algorithm in (:ga, :pso, :sa)
            a = solve_tsp(distances; algorithm, seed=9, max_evaluations=200, population=10, start=3)
            b = solve_tsp(distances; algorithm, seed=9, max_evaluations=200, population=10, start=3)
            @test a.route == b.route
            @test a.convergence == b.convergence
            @test a.evaluations == length(a.convergence) == 200
            @test a.route[1] == 3
            @test sort(a.route) == 1:4
            @test a.distance ≈ route_distance(a.route, distances) atol=1e-12
            @test a.distance ≈ 4.0 atol=1e-12
            @test all(diff(a.convergence) .<= 0)
            @test a.convergence[end] == a.distance
            # A local RNG must not alter the caller's default RNG stream.
            Random.seed!(10); expected = rand()
            Random.seed!(10); solve_tsp(distances; algorithm, max_evaluations=20)
            @test rand() == expected
        end
    end
end
