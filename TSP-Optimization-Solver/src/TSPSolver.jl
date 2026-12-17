"""GUI-independent, seeded permutation heuristics for symmetric TSP."""
module TSPSolver

using Random

export SolveResult, solve_tsp, route_distance, euclidean_distances

"""A best-so-far route, one convergence entry per objective call, and runtime."""
struct SolveResult
    route::Vector{Int}
    distance::Float64
    convergence::Vector{Float64}
    evaluations::Int
    elapsed_seconds::Float64
    algorithm::Symbol
    seed::Int
end

function validate_distances(distances)
    n, m = size(distances)
    n == m && n >= 3 || throw(ArgumentError("Need a square matrix of at least 3 cities"))
    all(isfinite, distances) && all(>=(0), distances) ||
        throw(ArgumentError("Distances must be finite and nonnegative"))
    isapprox(distances, transpose(distances); atol=1e-10, rtol=1e-10) ||
        throw(ArgumentError("This solver requires symmetric distances"))
    all(i -> abs(distances[i, i]) <= 1e-10, 1:n) ||
        throw(ArgumentError("Diagonal distances must be zero"))
    return n
end

function _route_distance(route, distances)
    total = distances[route[end], route[1]]
    for i in 1:(length(route) - 1)
        total += distances[route[i], route[i + 1]]
    end
    return Float64(total)
end

"""Distance of a permutation tour, including exactly one closing edge."""
function route_distance(route::AbstractVector{<:Integer}, distances::AbstractMatrix)
    n = validate_distances(distances)
    sort(collect(route)) == collect(1:n) || throw(ArgumentError("Route must be a permutation"))
    return _route_distance(route, distances)
end

"""Pairwise Euclidean distances for rows of a finite coordinate matrix."""
function euclidean_distances(coordinates::AbstractMatrix{<:Real})
    size(coordinates, 1) >= 3 && size(coordinates, 2) >= 1 && all(isfinite, coordinates) ||
        throw(ArgumentError("Need at least three finite coordinate rows"))
    n = size(coordinates, 1)
    distances = zeros(n, n)
    for i in 1:n, j in (i + 1):n
        distances[i, j] = sqrt(sum(abs2, coordinates[i, :] - coordinates[j, :]))
        distances[j, i] = distances[i, j]
    end
    return distances
end

mutable struct SearchState
    best::Float64
    route::Vector{Int}
    history::Vector{Float64}
end

function consider!(state, route, distances)
    value = _route_distance(route, distances)
    if value < state.best
        state.best = value
        state.route = copy(route)
    end
    push!(state.history, state.best)
    return value
end

function inverse_mutation(rng, route)
    a, b = sort(randperm(rng, length(route))[1:2])
    result = copy(route)
    result[a:b] = reverse(result[a:b])
    return result
end

function ordered_crossover(rng, first, second)
    n = length(first)
    a, b = sort(randperm(rng, n)[1:2])
    child = zeros(Int, n)
    child[a:b] = first[a:b]
    unused = [city for city in second if city ∉ first[a:b]]
    child[[i for i in 1:n if i < a || i > b]] = unused
    return child
end

function move_towards(rng, route, target, probability)
    result = copy(route)
    for i in eachindex(result)
        if rand(rng) < probability
            j = findfirst(==(target[i]), result)
            result[i], result[j] = result[j], result[i]
        end
    end
    return result
end

function genetic!(state, distances, rng, budget, population)
    n = size(distances, 1)
    routes = [randperm(rng, n) for _ in 1:population]
    values = [consider!(state, route, distances) for route in routes]
    while length(state.history) < budget
        # Steady-state elitism: a child replaces only a worse population member.
        parents = [let indices = rand(rng, 1:population, 3)
                       routes[indices[argmin(values[indices])]]
                   end for _ in 1:2]
        child = rand(rng) < 0.9 ? ordered_crossover(rng, parents...) : copy(parents[1])
        if rand(rng) < 0.2
            child = inverse_mutation(rng, child)
        end
        value = consider!(state, child, distances)
        worst = argmax(values)
        if value < values[worst]
            routes[worst], values[worst] = child, value
        end
    end
    return nothing
end

function particle_swarm!(state, distances, rng, budget, population)
    n = size(distances, 1)
    positions = [randperm(rng, n) for _ in 1:population]
    personal = deepcopy(positions)
    values = [consider!(state, route, distances) for route in positions]
    index = 1
    while length(state.history) < budget
        route = move_towards(rng, positions[index], personal[index], 0.75)
        route = move_towards(rng, route, state.route, 0.25)
        route = inverse_mutation(rng, route)
        value = consider!(state, route, distances)
        positions[index] = route
        if value < values[index]
            personal[index], values[index] = copy(route), value
        end
        index = mod1(index + 1, population)
    end
    return nothing
end

function anneal!(state, distances, rng, budget, temperature, cooling)
    route = randperm(rng, size(distances, 1))
    value = consider!(state, route, distances)
    while length(state.history) < budget
        candidate = inverse_mutation(rng, route)
        candidate_value = consider!(state, candidate, distances)
        delta = candidate_value - value
        if delta <= 0 || rand(rng) < exp(-delta / max(temperature, eps(Float64)))
            route, value = candidate, candidate_value
        end
        temperature *= cooling
    end
    return nothing
end

"""
    solve_tsp(distances; algorithm=:ga, seed=42, max_evaluations=10000,
              population=50, start=1, temperature=100.0, cooling=0.9995)

Run `:ga`, permutation `:pso` or `:sa` with an exact objective-evaluation budget.
The start city rotates the returned cycle without changing its length. No global
random state or GUI state is changed. Algorithms are educational heuristics and
do not certify a global optimum. PSO uses permutation swaps, not continuous velocity.
"""
function solve_tsp(distances::AbstractMatrix{<:Real}; algorithm::Symbol=:ga,
                   seed::Int=42, max_evaluations::Int=10000, population::Int=50,
                   start::Int=1, temperature::Real=100.0, cooling::Real=0.9995)
    n = validate_distances(distances)
    algorithm in (:ga, :pso, :sa) || throw(ArgumentError("Unknown algorithm"))
    max_evaluations >= 2 && population >= 2 && 1 <= start <= n ||
        throw(ArgumentError("Invalid budget, population or start city"))
    isfinite(temperature) && temperature > 0 && 0 < cooling <= 1 ||
        throw(ArgumentError("Invalid annealing temperature or cooling"))
    rng = MersenneTwister(seed)
    state = SearchState(Inf, Int[], Float64[])
    sizehint!(state.history, max_evaluations)
    began = time_ns()
    population = min(population, max_evaluations)
    if algorithm == :ga
        genetic!(state, distances, rng, max_evaluations, population)
    elseif algorithm == :pso
        particle_swarm!(state, distances, rng, max_evaluations, population)
    else
        anneal!(state, distances, rng, max_evaluations, temperature, cooling)
    end
    route = circshift(state.route, 1 - findfirst(==(start), state.route))
    return SolveResult(route, state.best, state.history, length(state.history),
                       (time_ns() - began) / 1e9, algorithm, seed)
end

end # module
