"""
genetic_algorithm.py - GA with giant-tour representation, Split decoding,
and a separate memetic variant (bounded 2-opt inside each route).

Chromosome = a permutation of customers 1..n (a Python list), no depot.
Fitness    = penalized cost of the best split into <= K routes:
             distance + lam * (total overload), lam = max distance / 10.
             Only solutions with overload 0 can become the reported best.

Why a penalty: on very tight instances (A-n45-k6: demand 593 for 6 x 100) almost
no random giant tour has a capacity-feasible split into K routes, so with
"infeasible = inf" nearly all individuals look equally bad. The penalty ranks
them by how much they overload. This is the Bin Packing difficulty of Task 1.
"""

import math
import random
import time

import utils


# ---------------------------------------------------------------- Split (DP)

def split_classic(tour, instance, dist):
    """Classical Split (Prins 2004) WITHOUT a fleet limit -> (cost, routes).

    DAG: nodes 0..n, arc (i, j) if tour[i..j-1] fits in one vehicle,
    cost = one route serving exactly those customers.
    V[0] = 0,  V[j] = min_{i < j, arc (i,j)} V[i] + cost(i, j).
    O(n * L) time (L = max customers per route), O(n^2) if L ~ n; O(n) memory.
    Used for the complexity comparison and the Split demo; the GA uses split().
    """
    n = len(tour)
    demands, capacity = instance["demands"], instance["capacity"]
    V = [math.inf] * (n + 1)
    parent = [-1] * (n + 1)
    V[0] = 0
    for i in range(n):
        load = 0
        inner = 0
        for j in range(i + 1, n + 1):
            u = tour[j - 1]
            load += demands[u]
            if load > capacity:
                break
            if j > i + 1:
                inner += dist[tour[j - 2]][u]
            cost = dist[0][tour[i]] + inner + dist[u][0]
            if V[i] + cost < V[j]:
                V[j] = V[i] + cost
                parent[j] = i
    if V[n] == math.inf:
        return math.inf, None
    routes, j = [], n
    while j > 0:
        i = parent[j]
        routes.append(tour[i:j])
        j = i
    return V[n], routes[::-1]


def split(tour, instance, dist, penalty_weight=None):
    """Best cut of `tour` into at most K routes -> (value, routes, overload).
    Returns (inf, None, None) if no cut with <= K routes is allowed.

    penalty_weight=None (strict): arc (i, j) only if its load <= Q; value = distance.
    penalty_weight=lam  (GA):     arc if load <= 2Q, cost += lam * max(0, load - Q).

    V[k][j] = cheapest way to serve the first j customers with exactly k routes
    V[0][0] = 0;  V[k][j] = min_{i < j, arc (i, j)} V[k-1][i] + cost(i, j)
    answer = min_{k <= K} V[k][n].
    Time O(K * n * L), memory O(K * n). (Penalty mode: L at most doubles.)
    """
    n = len(tour)
    K = instance["K"]
    demands, capacity = instance["demands"], instance["capacity"]
    penalized = penalty_weight is not None
    limit = 2 * capacity if penalized else capacity
    INF = math.inf
    V = [[INF] * (n + 1) for _ in range(K + 1)]
    parent = [[-1] * (n + 1) for _ in range(K + 1)]
    V[0][0] = 0
    for i in range(n):
        max_k = min(K, i + 1)              # i customers need at most i routes before
        load = 0
        inner = 0
        for j in range(i + 1, n + 1):
            u = tour[j - 1]
            load += demands[u]
            if load > limit:
                break
            if j > i + 1:
                inner += dist[tour[j - 2]][u]
            cost = dist[0][tour[i]] + inner + dist[u][0]
            if penalized and load > capacity:
                cost += penalty_weight * (load - capacity)
            for k in range(1, max_k + 1):
                value = V[k - 1][i] + cost
                if value < V[k][j]:
                    V[k][j] = value
                    parent[k][j] = i
    best_k = min(range(1, K + 1), key=lambda k: V[k][n])
    if V[best_k][n] == INF:
        return INF, None, None
    routes, j, k = [], n, best_k
    while k > 0:
        i = parent[k][j]
        routes.append(tour[i:j])
        j = i
        k -= 1
    routes.reverse()
    overload = sum(max(0, utils.route_load(r, demands) - capacity) for r in routes)
    return V[best_k][n], routes, overload


def split_arcs(tour, instance, dist):
    """All capacity-feasible arcs (i, j, cost, load) of the Split DAG (for the app demo)."""
    demands, capacity = instance["demands"], instance["capacity"]
    arcs = []
    for i in range(len(tour)):
        load = 0
        inner = 0
        for j in range(i + 1, len(tour) + 1):
            u = tour[j - 1]
            load += demands[u]
            if load > capacity:
                break
            if j > i + 1:
                inner += dist[tour[j - 2]][u]
            arcs.append((i, j, dist[0][tour[i]] + inner + dist[u][0], load))
    return arcs


# ---------------------------------------------------------------- operators

def tournament_select(population, fitness, rng):
    """Binary tournament: index of the better of two random individuals."""
    a = rng.randrange(len(population))
    b = rng.randrange(len(population))
    return a if fitness[a] <= fitness[b] else b


def order_crossover(parent1, parent2, rng):
    """OX: keep parent1[a:b], fill the rest in parent2's order starting after b."""
    n = len(parent1)
    if n < 2:
        return list(parent1)
    a, b = sorted(rng.sample(range(n + 1), 2))
    child = [None] * n
    child[a:b] = parent1[a:b]
    used = set(parent1[a:b])
    position = b % n
    for k in range(n):
        gene = parent2[(b + k) % n]
        if gene in used:
            continue
        while child[position] is not None:
            position = (position + 1) % n
        child[position] = gene
    return child


def swap_mutation(tour, rng):
    t = list(tour)
    if len(t) >= 2:
        i, j = rng.sample(range(len(t)), 2)
        t[i], t[j] = t[j], t[i]
    return t


def inversion_mutation(tour, rng):
    t = list(tour)
    if len(t) >= 2:
        i, j = sorted(rng.sample(range(len(t)), 2))
        t[i:j + 1] = t[i:j + 1][::-1]
    return t


def insertion_mutation(tour, rng):
    t = list(tour)
    if len(t) >= 2:
        u = t.pop(rng.randrange(len(t)))
        t.insert(rng.randrange(len(t) + 1), u)
    return t


MUTATIONS = {"swap": swap_mutation, "inversion": inversion_mutation,
             "insertion": insertion_mutation}


def sweep_tour(instance, rng):
    """Sweep giant tour (idea of Gillett & Miller 1974): customers sorted by polar
    angle around the depot, from a random start angle and in a random direction.
    Neighbouring customers in the tour are close in angle, so Split cuts it into
    compact 'pie slice' routes. O(n log n)."""
    x0, y0 = instance["coords"][0]
    start = rng.uniform(0, 2 * math.pi)
    direction = rng.choice([1, -1])

    def angle(c):
        x, y = instance["coords"][c]
        return (direction * math.atan2(y - y0, x - x0) - start) % (2 * math.pi)

    return sorted(range(1, len(instance["coords"])), key=angle)


# ---------------------------------------------------------------- memetic step

def two_opt_route(route, dist, max_passes=5):
    """Bounded 2-opt on one route: at most `max_passes` full scans, each scan
    applies every improving reversal it finds (first improvement).
    One scan is O(L^2) -> O(max_passes * L^2) per route. Never makes it worse."""
    path = [0] + list(route) + [0]
    for _ in range(max_passes):
        improved = False
        for i in range(1, len(path) - 2):
            for j in range(i + 1, len(path) - 1):
                delta = (dist[path[i - 1]][path[j]] + dist[path[i]][path[j + 1]]
                         - dist[path[i - 1]][path[i]] - dist[path[j]][path[j + 1]])
                if delta < -1e-9:
                    path[i:j + 1] = path[i:j + 1][::-1]
                    improved = True
        if not improved:
            break
    return path[1:-1]


# ---------------------------------------------------------------- main loop

def genetic_algorithm(instance, dist, seed, time_limit, pop_size=50,
                      crossover_rate=0.9, mutation_rate=0.2, elite_count=2,
                      mutation="swap", memetic=False, initial_routes=None,
                      init_sweep_fraction=0.5, max_generations=None,
                      progress=None, progress_interval=0.5):
    """Generational GA with elitism. Stops at the time limit (checked after every
    child) or after max_generations. Returns a result dict; "cost" is math.inf and
    "routes" is None if no feasible solution was ever found (never hidden)."""
    rng = random.Random(seed)
    start = time.perf_counter()
    n = len(instance["coords"]) - 1
    lam = max(max(row) for row in dist) / 10
    mutate = MUTATIONS[mutation]
    pop_size = max(2, min(pop_size, math.factorial(n) if n <= 10 else pop_size))
    elite_count = min(elite_count, pop_size - 1)

    best = {"cost": math.inf, "routes": None}
    history = []

    def elapsed():
        return time.perf_counter() - start

    def evaluate(child):
        value, routes, overload = split(child, instance, dist, lam)
        if memetic and routes is not None:          # Lamarckian: write the result back
            routes = [two_opt_route(r, dist) for r in routes]
            child = utils.giant_tour(routes)
            value, routes, overload = split(child, instance, dist, lam)
        if overload == 0 and routes is not None and value < best["cost"] - 1e-9:
            best["cost"], best["routes"] = value, routes
            history.append((elapsed(), value))
        return child, value

    # initial population: CW seed + sweep tours + random permutations, all distinct
    # (attempts are bounded, so tiny n can never cause an infinite loop)
    population, seen = [], set()
    if initial_routes:
        tour = utils.giant_tour(initial_routes)
        population.append(tour)
        seen.add(tuple(tour))
    num_sweep = int(init_sweep_fraction * pop_size)
    attempts = 0
    while len(population) < pop_size and attempts < 100 * pop_size:
        attempts += 1
        if attempts <= num_sweep:
            tour = sweep_tour(instance, rng)
        else:
            tour = list(range(1, n + 1))
            rng.shuffle(tour)
        if tuple(tour) not in seen:
            population.append(tour)
            seen.add(tuple(tour))
    while len(population) < pop_size:                # only for extremely small n
        population.append(list(population[len(population) % len(population)]))

    fitness = []
    for k in range(len(population)):
        population[k], value = evaluate(population[k])
        fitness.append(value)

    generations = 0
    diversity_history = [(elapsed(), len(set(fitness)) / pop_size)]
    last_report = -1.0
    out_of_time = False
    while not out_of_time and (max_generations is None or generations < max_generations):
        if time_limit is not None and elapsed() >= time_limit:
            break
        order = sorted(range(pop_size), key=lambda k: fitness[k])
        new_population = [list(population[k]) for k in order[:elite_count]]
        new_fitness = [fitness[k] for k in order[:elite_count]]
        seen = {tuple(t) for t in new_population}
        rejected = 0
        while len(new_population) < pop_size:
            p1 = population[tournament_select(population, fitness, rng)]
            p2 = population[tournament_select(population, fitness, rng)]
            if rng.random() < crossover_rate:
                child = order_crossover(p1, p2, rng)
            else:
                child = list(p1)
            if rng.random() < mutation_rate or tuple(child) in seen:
                child = mutate(child, rng)
            child, value = evaluate(child)
            if tuple(child) in seen and rejected < 10 * pop_size:
                rejected += 1                         # duplicate: reject (bounded)
                continue
            new_population.append(child)
            new_fitness.append(value)
            seen.add(tuple(child))
            if time_limit is not None and elapsed() >= time_limit:
                out_of_time = True
                break
        if out_of_time:
            break                                     # incomplete generation is discarded
        population, fitness = new_population, new_fitness
        generations += 1
        diversity_history.append((elapsed(), len(set(fitness)) / pop_size))
        if progress is not None and elapsed() - last_report >= progress_interval:
            last_report = elapsed()
            progress({"iteration": generations, "elapsed": last_report,
                      "best_cost": best["cost"], "best_routes": best["routes"],
                      "history": list(history)})

    return {
        "routes": best["routes"],
        "cost": best["cost"],
        "feasible": best["routes"] is not None,
        "history": history,
        "generations": generations,
        "iterations": generations,
        "time": elapsed(),
        "final_diversity": len(set(fitness)) / pop_size,
        "diversity_history": diversity_history,
        "config": {"pop_size": pop_size, "crossover_rate": crossover_rate,
                   "mutation_rate": mutation_rate, "elite_count": elite_count,
                   "mutation": mutation, "memetic": memetic, "lambda": lam,
                   "init_sweep_fraction": init_sweep_fraction},
    }


def memetic_genetic_algorithm(instance, dist, seed, time_limit, **options):
    """The memetic GA (bonus): the same GA, but every child gets bounded 2-opt."""
    options["memetic"] = True
    return genetic_algorithm(instance, dist, seed, time_limit, **options)
