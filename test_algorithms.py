"""
test_algorithms.py - essential correctness tests.

Run:   python test_algorithms.py          (no extra dependency)
  or:  python -m pytest test_algorithms.py   (if you have pytest)

Facts used below were checked against the raw benchmark files):
    A-n32-k5: 31 customers, Q = 100, K = 5, total demand 410, depot (82, 76),
              optimal cost 784;  A-n45-k6: optimal cost 944.
"""

import copy
import itertools
import math
import random

import instance as inst
import utils
import clarke_wright as cw
import exact_solver as ex
import genetic_algorithm as ga
import tabu_search as ts


# ------------------------------------------------------------------ helpers

def small_instance(points, demands, capacity, K, penalty=150, rounded=False):
    """Hand-made instance. points[0] is the depot."""
    return {"name": "hand", "coords": [tuple(p) for p in points],
            "demands": list(demands), "capacity": capacity, "K": K,
            "rounded": rounded, "penalty": penalty, "border_x": 500, "seed": None}


def a32():
    instance = inst.read_cvrplib("data/benchmarks/A-n32-k5.vrp")
    return instance, utils.distance_matrix(instance)


def arcs_of(routes):
    arcs = set()
    for r in routes:
        path = [0] + r + [0]
        for x, y in zip(path, path[1:]):
            arcs.add((min(x, y), max(x, y)))
    return arcs


def is_permutation(tour, n):
    return sorted(tour) == list(range(1, n + 1))


# ------------------------------------------------------------------ instance.py / utils.py

def test_parser_a_n32_k5():
    instance = inst.read_cvrplib("data/benchmarks/A-n32-k5.vrp")
    assert len(instance["coords"]) == 32
    assert instance["coords"][0] == (82, 76) or instance["coords"][0] == (82.0, 76.0)
    assert instance["capacity"] == 100 and instance["K"] == 5
    assert instance["demands"][0] == 0 and sum(instance["demands"]) == 410
    assert instance["rounded"] is True and instance["penalty"] == 0


def test_parser_other_benchmarks():
    expected = {"A-n45-k6": (45, 6), "A-n60-k9": (60, 9), "A-n80-k10": (80, 10)}
    for name, (nodes, K) in expected.items():
        instance = inst.read_cvrplib(f"data/benchmarks/{name}.vrp")
        assert len(instance["coords"]) == nodes and instance["K"] == K
        assert all(q <= instance["capacity"] for q in instance["demands"])


def test_nint_rounding():
    instance, dist = a32()
    # depot (82,76) -> node 1 (96,44): sqrt(1220) = 34.93 -> 35
    assert dist[0][1] == 35
    assert all(isinstance(dist[i][j], int) for i in range(5) for j in range(5))


def test_bks_solutions_recompute():
    """The single most important data test: parser + rounding + cost + checker."""
    for name, bks in [("A-n32-k5", 784), ("A-n45-k6", 944)]:
        instance = inst.read_cvrplib(f"data/benchmarks/{name}.vrp")
        dist = utils.distance_matrix(instance)
        routes, file_cost = inst.read_solution(f"data/benchmarks/{name}.sol")
        assert file_cost == bks
        assert utils.solution_cost(routes, dist) == bks
        ok, msg = utils.check_solution(routes, instance, bks)
        assert ok, msg


def test_bks_table():
    bks = inst.read_bks()
    assert bks == {"A-n32-k5": 784, "A-n45-k6": 944, "A-n60-k9": 1354, "A-n80-k10": 1763}


def test_bosphorus_penalty():
    h = small_instance([(500, 500), (400, 500), (300, 500), (600, 500)], [0, 1, 1, 1], 10, 3)
    assert utils.side(499.99) == "EU" and utils.side(500) == "AS"
    assert abs(utils.distance(h, 1, 2) - 100) < 1e-9           # same side
    assert abs(utils.distance(h, 1, 3) - (200 + 150)) < 1e-9   # crossing
    assert abs(utils.distance(h, 0, 1) - (100 + 150)) < 1e-9   # depot is Asian side
    assert abs(utils.distance(h, 0, 3) - 100) < 1e-9
    assert utils.distance(h, 2, 2) == 0


def test_checker_rejects_bad_solutions():
    h = small_instance([(500, 500), (600, 500), (700, 500), (800, 500)], [0, 6, 6, 6], 10, 2)
    dist = utils.distance_matrix(h)
    good = [[1], [2, 3]]
    assert not utils.check_solution(good, h, utils.solution_cost(good, dist))[0]  # load 12 > 10
    good = [[1, 2], [3]]
    h["capacity"] = 12
    assert utils.check_solution(good, h, utils.solution_cost(good, dist))[0]
    bad_cases = [
        [[1, 2]],              # customer 3 missing
        [[1, 2], [3, 1]],      # customer 1 twice
        [[1], [2], [3]],       # 3 routes > K = 2
        [[1, 0, 2], [3]],      # depot inside a route
        [[1, 2], []],          # empty route (3 missing as well)
        [[1, 2], [3, 4]],      # unknown customer
    ]
    for routes in bad_cases:
        assert not utils.check_solution(routes, h, 0)[0], routes
    assert not utils.check_solution(good, h, utils.solution_cost(good, dist) + 1)[0]  # wrong cost


def test_count_crossing_routes():
    h = small_instance([(500, 500), (400, 500), (600, 500), (700, 500)], [0, 1, 1, 1], 10, 3)
    assert utils.count_crossing_routes([[1], [2, 3]], h) == 1
    assert utils.count_crossing_routes([[2, 1, 3]], h) == 1


def test_medidrone_generator_rules():
    a = inst.generate_instance("medidrone", 100, 11461, 100, clustered=True)
    b = inst.generate_instance("medidrone", 100, 11461, 100, clustered=True)
    assert a == b                                            # deterministic
    assert a["seed"] == 11461 and a["penalty"] == 150 and a["rounded"] is False
    assert len(a["coords"]) == 101 and a["coords"][0] == (500.0, 500.0)
    assert all(0 <= x <= 1000 and 0 <= y <= 1000 for x, y in a["coords"])
    assert all(1 <= q <= 30 for q in a["demands"][1:])
    assert a["capacity"] == 100
    assert a["K"] == math.ceil(sum(a["demands"]) / 100) + 1
    sides = {utils.side(x) for x, y in a["coords"][1:]}
    assert sides == {"EU", "AS"}


def test_json_round_trip(tmp_path=None):
    import os, tempfile
    a = inst.generate_instance("medidrone", 100, 11461, 100, clustered=True)
    path = os.path.join(tempfile.mkdtemp(), "x.json")
    inst.save_instance_json(a, path)
    assert inst.load_instance_json(path) == a


def test_medidrone_triangle_inequality():
    """Checks the Task 1 metric proof numerically on the real instance (all triples)."""
    a = inst.generate_instance("medidrone", 100, 11461, 100, clustered=True)
    d = utils.distance_matrix(a)
    m = len(d)
    for i in range(m):
        di = d[i]
        for k in range(m):
            dik = di[k]
            dk = d[k]
            for j in range(m):
                assert di[j] <= dik + dk[j] + 1e-9


def test_tiny_instances_need_several_vehicles_and_are_feasible():
    for n in (7, 8, 9):
        t = inst.generate_tiny_instance(n, 11461 + n)
        assert len(t["coords"]) == n + 1
        assert sum(t["demands"]) > t["capacity"]                 # >= 2 vehicles needed
        assert inst.first_fit_decreasing(t["demands"], t["capacity"]) <= t["K"]


# ------------------------------------------------------------------ clarke_wright.py

def test_savings_sorted():
    instance, dist = a32()
    s = cw.compute_savings(dist, 31)
    assert len(s) == 31 * 30 // 2
    assert all(s[k][0] >= s[k + 1][0] for k in range(len(s) - 1))


def test_clarke_wright_feasible():
    for name in ["A-n32-k5", "A-n45-k6", "A-n60-k9", "A-n80-k10"]:
        instance = inst.read_cvrplib(f"data/benchmarks/{name}.vrp")
        dist = utils.distance_matrix(instance)
        routes = cw.clarke_wright(instance, dist)
        relaxed = dict(instance, K=len(instance["demands"]))     # raw CW may exceed K
        ok, msg = utils.check_solution(routes, relaxed, utils.solution_cost(routes, dist))
        assert ok, (name, msg)
        start, how = cw.initial_solution(instance, dist)
        assert how in ("cw", "cw+repair", "cw+split")
        assert len(start) <= instance["K"], name                 # fleet always respected
        # capacity may be violated only in the "cw+split" case (TS repairs it)
        loose = dict(instance, capacity=10 ** 9)
        ok, msg = utils.check_solution(start, loose, utils.solution_cost(start, dist))
        assert ok, (name, msg)
        if how != "cw+split":
            assert utils.check_solution(start, instance, utils.solution_cost(start, dist))[0]
        print("      ", name, "CW routes", len(routes), "K", instance["K"], "start:", how)


# ------------------------------------------------------------------ exact_solver.py

def brute_force_tsp(instance, dist):
    n = len(instance["coords"]) - 1
    return min(utils.route_cost(list(p), dist) for p in itertools.permutations(range(1, n + 1)))


def test_exact_equals_tsp_when_one_vehicle():
    t = inst.generate_tiny_instance(7, 11468)
    t = dict(t, capacity=10 ** 6, K=1)
    dist = utils.distance_matrix(t)
    cost, routes = ex.solve_exact(t, dist)
    assert abs(cost - brute_force_tsp(t, dist)) < 1e-6 and len(routes) == 1


def test_exact_on_tiny_instances():
    for n in (7, 8, 9):
        t = inst.generate_tiny_instance(n, 11461 + n)
        dist = utils.distance_matrix(t)
        cost, routes = ex.solve_exact(t, dist)
        ok, msg = utils.check_solution(routes, t, cost)
        assert ok, msg
        assert len(routes) >= 2
        cw_routes = cw.clarke_wright(t, dist)
        if len(cw_routes) <= t["K"]:
            assert cost <= utils.solution_cost(cw_routes, dist) + 1e-6


# ------------------------------------------------------------------ genetic_algorithm.py

def brute_force_split(tour, instance, dist, lam=None):
    """Try every set of cut points (2^(n-1)); slow but obviously correct.
    lam=None: strict capacity; otherwise distance + lam * overload (load <= 2Q)."""
    n = len(tour)
    best = math.inf
    for mask in range(2 ** (n - 1)):
        routes, current = [], [tour[0]]
        for k in range(1, n):
            if mask >> (k - 1) & 1:
                routes.append(current)
                current = []
            current.append(tour[k])
        routes.append(current)
        if len(routes) > instance["K"]:
            continue
        loads = [utils.route_load(r, instance["demands"]) for r in routes]
        Q = instance["capacity"]
        if lam is None:
            if any(x > Q for x in loads):
                continue
            value = utils.solution_cost(routes, dist)
        else:
            if any(x > 2 * Q for x in loads):
                continue
            value = utils.solution_cost(routes, dist) + lam * sum(max(0, x - Q) for x in loads)
        best = min(best, value)
    return best


def test_split_is_optimal_and_respects_k():
    rng = random.Random(1)
    for n in (7, 8, 9):
        t = inst.generate_tiny_instance(n, 11461 + n)
        dist = utils.distance_matrix(t)
        for _ in range(30):
            tour = list(range(1, n + 1))
            rng.shuffle(tour)
            cost, routes, over = ga.split(tour, t, dist)
            expected = brute_force_split(tour, t, dist)
            if expected == math.inf:
                assert cost == math.inf and routes is None
            else:
                assert abs(cost - expected) < 1e-6 and over == 0
                assert [c for r in routes for c in r] == tour      # order kept
                ok, msg = utils.check_solution(routes, t, cost)
                assert ok, msg
            # penalty mode (used by the GA)
            tight = dict(t, K=t["K"] - 1)                        # force some overload
            lam = 7.5
            value, routes, over = ga.split(tour, tight, dist, lam)
            expected = brute_force_split(tour, tight, dist, lam)
            assert abs(value - expected) < 1e-6
            if routes is not None:
                assert len(routes) <= tight["K"]
                real_over = sum(max(0, utils.route_load(r, t["demands"]) - t["capacity"]) for r in routes)
                assert real_over == over
                assert abs(value - utils.solution_cost(routes, dist) - lam * over) < 1e-6


def test_split_returns_inf_when_k_too_small():
    h = small_instance([(500, 500), (600, 500), (700, 500)], [0, 8, 8], 10, 1)
    dist = utils.distance_matrix(h)
    cost, routes, over = ga.split([1, 2], h, dist)
    assert cost == math.inf and routes is None
    value, routes, over = ga.split([1, 2], h, dist, 10)       # penalty mode: 1 route, overload 6
    assert routes == [[1, 2]] and over == 6


def test_operators_keep_permutation():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(2, 30)
        p1 = list(range(1, n + 1)); rng.shuffle(p1)
        p2 = list(range(1, n + 1)); rng.shuffle(p2)
        child = ga.order_crossover(p1, p2, rng)
        assert is_permutation(child, n)
        for name, mutate in ga.MUTATIONS.items():
            before = list(child)
            mutated = mutate(child, rng)
            assert is_permutation(mutated, n), name
            assert child == before, name + " must not change its input"


def test_two_opt_route_never_worse():
    instance, dist = a32()
    rng = random.Random(3)
    for _ in range(50):
        route = rng.sample(range(1, 32), 8)
        improved = ga.two_opt_route(list(route), dist)
        assert sorted(improved) == sorted(route)
        assert utils.route_cost(improved, dist) <= utils.route_cost(route, dist)


# ------------------------------------------------------------------ tabu_search.py

def random_move(routes, rng):
    kind = rng.choice(["relocate", "swap", "two_opt"])
    if kind == "two_opt":
        candidates = [r for r in range(len(routes)) if len(routes[r]) >= 2]
        r = rng.choice(candidates)
        i, j = sorted(rng.sample(range(len(routes[r])), 2))
        return ("two_opt", r, i, j)
    r1, r2 = rng.sample(range(len(routes)), 2)
    p1 = rng.randrange(len(routes[r1]))
    if kind == "relocate":
        return ("relocate", r1, p1, r2, rng.randrange(len(routes[r2]) + 1))
    return ("swap", r1, p1, r2, rng.randrange(len(routes[r2])))


def move_delta(routes, move, dist):
    if move[0] == "relocate":
        return ts.relocate_delta(routes, *move[1:], dist)
    if move[0] == "swap":
        return ts.swap_delta(routes, *move[1:], dist)
    return ts.two_opt_delta(routes[move[1]], move[2], move[3], dist)


def test_delta_equals_full_recomputation():
    """Every O(1) delta (distance AND overload) must equal the change of the
    penalized cost recomputed from scratch. Moves are random, so many of them
    overload a route - exactly what the penalty version of TS must handle."""
    instance, dist = a32()
    rng = random.Random(11)
    lam = 13.0
    q, Q = instance["demands"], instance["capacity"]
    routes = cw.clarke_wright(instance, dist)
    for _ in range(3000):
        if len(routes) < 3:
            routes = cw.clarke_wright(instance, dist)
        move = random_move(routes, rng)
        loads = [utils.route_load(r, q) for r in routes]
        d_dist = move_delta(routes, move, dist)
        d_over = ts.overload_delta(loads, move, routes, q, Q)
        arcs = ts.added_arcs(routes, move)
        new_routes = copy.deepcopy(routes)
        ts.apply_move(new_routes, move)
        real = (ts.penalized_cost(new_routes, instance, dist, lam)
                - ts.penalized_cost(routes, instance, dist, lam))
        assert abs(d_dist + lam * d_over - real) < 1e-9, (move, d_dist, d_over, real)
        assert set(arcs) - {(0, 0)} <= arcs_of(new_routes), move
        routes = new_routes                                    # random walk


def test_relocate_that_empties_a_route():
    h = small_instance([(500, 500), (600, 600), (700, 500), (650, 400)], [0, 1, 1, 1], 10, 2)
    dist = utils.distance_matrix(h)
    routes = [[1], [2, 3]]
    move = ("relocate", 0, 0, 1, 1)
    delta = ts.relocate_delta(routes, 0, 0, 1, 1, dist)
    new_routes = copy.deepcopy(routes)
    ts.apply_move(new_routes, move)
    assert new_routes == [[2, 1, 3]]                       # empty route deleted
    assert abs(utils.solution_cost(new_routes, dist) - utils.solution_cost(routes, dist) - delta) < 1e-9


# ------------------------------------------------------------------ short end-to-end runs

def test_short_runs_are_feasible_and_not_below_optimum():
    """A cost below the proven optimum 784 is impossible -> it would reveal a bug."""
    instance, dist = a32()
    start, how = cw.initial_solution(instance, dist)
    runs = [
        ga.genetic_algorithm(instance, dist, seed=1, time_limit=2, initial_routes=start),
        ga.genetic_algorithm(instance, dist, seed=1, time_limit=2, initial_routes=start, memetic=True),
        ts.tabu_search(instance, dist, seed=1, time_limit=2, initial_routes=start),
    ]
    for result in runs:
        ok, msg = utils.check_solution(result["routes"], instance, result["cost"])
        assert ok, msg
        assert result["cost"] >= 784
        assert result["history"] and result["history"][-1][1] == result["cost"]


def test_metaheuristics_reach_tiny_optimum_sometimes():
    t = inst.generate_tiny_instance(7, 11468)
    dist = utils.distance_matrix(t)
    optimum, _ = ex.solve_exact(t, dist)
    start, how = cw.initial_solution(t, dist)
    ga_cost = ga.genetic_algorithm(t, dist, seed=1, time_limit=1, initial_routes=start)["cost"]
    ts_cost = ts.tabu_search(t, dist, seed=1, time_limit=1, initial_routes=start)["cost"]
    assert ga_cost >= optimum - 1e-6 and ts_cost >= optimum - 1e-6
    # Not asserted equal: reaching the optimum is measured in experiment_tiny.


def test_tabu_quality_smoke():
    """Catches a cycling Tabu Search (e.g. a forgotten 'skip whole-route 2-opt'
    or a too-short tenure). A correct TS gets within 3% of 784 in 5 seconds
    on A-n32-k5 (our design check reached 784 itself)."""
    instance, dist = a32()
    start, how = cw.initial_solution(instance, dist)
    result = ts.tabu_search(instance, dist, seed=1, time_limit=5, initial_routes=start)
    print("       TS 5 s on A-n32-k5:", result["cost"], "iterations", result["iterations"])
    assert result["cost"] <= 784 * 1.03


# ------------------------------------------------------------------ regression and edge cases
# (added 2026-12-05 together with the implementation; none of the tests above was changed)

def test_checker_rejects_malformed_input():
    h = small_instance([(500, 500), (600, 500), (700, 500)], [0, 1, 1], 10, 2)
    dist = utils.distance_matrix(h)
    good = [[1, 2]]
    cost = utils.solution_cost(good, dist)
    assert utils.check_solution(good, h, cost)[0]
    assert not utils.check_solution(None, h, cost)[0]
    assert not utils.check_solution([[1, 2.0]], h, cost)[0]          # non-integer id
    assert not utils.check_solution([[1, -2]], h, cost)[0]           # negative id
    assert not utils.check_solution(good, h, math.inf)[0]            # infinite cost
    assert not utils.check_solution(good, h, None)[0]
    assert not utils.check_solution(good, h, cost + 1e-3)[0]         # small cost error


def test_validate_instance():
    assert inst.validate_instance(inst.load_instance("medidrone")) == []
    for name in inst.BENCHMARKS:
        assert inst.validate_instance(inst.load_instance(name)) == [], name
    bad = small_instance([(500, 500), (600, 500)], [0, 20], 10, 1)
    assert inst.validate_instance(bad)                               # demand > Q


def test_generated_json_matches_generator():
    """The committed JSON files are exactly what the specification produces."""
    assert inst.load_instance("medidrone") == inst.generate_instance("medidrone", 100, 11461, 100)
    for n in (7, 8, 9):
        assert inst.load_instance(f"tiny-n{n}") == inst.generate_tiny_instance(n, 11461 + n)
    p0 = inst.load_instance("medidrone-p0")
    assert p0["penalty"] == 0 and p0["coords"] == inst.load_instance("medidrone")["coords"]


def test_split_classic_equals_bounded_when_fleet_is_large():
    rng = random.Random(4)
    t = inst.load_instance("tiny-n9")
    dist = utils.distance_matrix(t)
    big = dict(t, K=9)
    for _ in range(20):
        tour = rng.sample(range(1, 10), 9)
        c1, r1 = ga.split_classic(tour, t, dist)
        c2, r2, over = ga.split(tour, big, dist)
        assert abs(c1 - c2) < 1e-9 and over == 0


def test_split_arcs_shortest_path():
    """Shortest path over split_arcs() gives the classic Split value (DAG demo is correct)."""
    t = inst.load_instance("tiny-n8")
    dist = utils.distance_matrix(t)
    tour = list(range(1, 9))
    arcs = ga.split_arcs(tour, t, dist)
    value = [0] + [math.inf] * 8
    for i, j, cost, load in sorted(arcs):
        assert load <= t["capacity"]
        value[j] = min(value[j], value[i] + cost)
    assert abs(value[8] - ga.split_classic(tour, t, dist)[0]) < 1e-9


def test_penalized_split_respects_fleet_on_benchmarks():
    instance = inst.load_instance("A-n45-k6")
    dist = utils.distance_matrix(instance)
    rng = random.Random(2)
    for _ in range(30):
        tour = rng.sample(range(1, 45), 44)
        value, routes, over = ga.split(tour, instance, dist, 13.0)
        assert routes is not None and len(routes) <= instance["K"]
        assert sorted(utils.giant_tour(routes)) == list(range(1, 45))


def brute_force_cvrp(instance, dist):
    """Every permutation, every cut set: the true optimum for very small n."""
    n = len(instance["coords"]) - 1
    best = math.inf
    for perm in itertools.permutations(range(1, n + 1)):
        best = min(best, brute_force_split(list(perm), instance, dist))
    return best


def test_exact_solver_matches_full_brute_force():
    for seed in (1, 2, 3):
        t = inst.generate_instance("bf", 6, seed, 40, clustered=False)
        dist = utils.distance_matrix(t)
        cost, routes = ex.solve_exact(t, dist)
        expected = brute_force_cvrp(t, dist)
        assert abs(cost - expected) < 1e-6, (seed, cost, expected)


def test_exact_solver_reports_infeasible():
    h = small_instance([(500, 500), (600, 500), (700, 500)], [0, 8, 8], 10, 1)
    cost, routes = ex.solve_exact(h, utils.distance_matrix(h))
    assert cost == math.inf and routes is None


def test_whole_route_reversal_is_excluded():
    routes = [[1, 2, 3, 4], [5, 6], [7]]
    moves = list(ts.generate_moves(routes))
    for m in moves:
        if m[0] == "two_opt":
            assert not (m[2] == 0 and m[3] == len(routes[m[1]]) - 1), m
    # size check: relocate n_i * sum_{r2 != r1}(len+1), swap pairs, 2-opt pairs minus whole routes
    relocate = sum(len(r1) * sum(len(r2) + 1 for k2, r2 in enumerate(routes) if k2 != k1)
                   for k1, r1 in enumerate(routes))
    swap = sum(len(routes[a]) * len(routes[b]) for a in range(3) for b in range(a + 1, 3))
    two_opt = sum(len(r) * (len(r) - 1) // 2 - (1 if len(r) >= 2 else 0) for r in routes)
    counts = {k: sum(1 for m in moves if m[0] == k) for k in ("relocate", "swap", "two_opt")}
    assert counts == {"relocate": relocate, "swap": swap, "two_opt": two_opt}


def test_tabu_expiration_and_aspiration():
    tabu_until = {(1, 2): 10}
    assert ts.is_tabu([(1, 2)], tabu_until, 9)
    assert not ts.is_tabu([(1, 2)], tabu_until, 10)          # expired exactly at tenure
    assert not ts.is_tabu([(3, 4)], tabu_until, 0)
    assert ts.aspiration(100, -5, 0, 0, 99)                  # feasible new best
    assert not ts.aspiration(100, -5, 0, 1, 50)              # infeasible result
    assert not ts.aspiration(100, -0.5, 0, 0, 99.4)          # 99.5 is not better than 99.4
    assert not ts.aspiration(100, -0.5, 0, 0, 99.5)          # equal is not better


def test_adaptive_penalty():
    assert ts.update_lambda(10, 10, 100, 1, 1000) == 15        # mostly infeasible -> stronger
    assert abs(ts.update_lambda(15, 90, 100, 1, 1000) - 10) < 1e-12
    assert ts.update_lambda(900, 0, 100, 1, 1000) == 1000      # clamped
    assert ts.update_lambda(1.2, 100, 100, 1, 1000) == 1


def test_tabu_from_overloaded_start_reports_only_feasible():
    instance = inst.load_instance("A-n45-k6")
    dist = utils.distance_matrix(instance)
    start, how = cw.initial_solution(instance, dist)
    assert how == "cw+split"
    result = ts.tabu_search(instance, dist, seed=3, time_limit=3, initial_routes=start)
    assert result["feasible"]
    ok, msg = utils.check_solution(result["routes"], instance, result["cost"])
    assert ok, msg


def test_tabu_does_not_stop_when_every_move_is_tabu():
    """Regression: on tiny instances tenure 20 makes all moves tabu after a few
    iterations; TS must continue (best tabu move) instead of stopping early."""
    t = inst.load_instance("tiny-n7")
    dist = utils.distance_matrix(t)
    start, how = cw.initial_solution(t, dist)
    result = ts.tabu_search(t, dist, seed=1, time_limit=None, initial_routes=start,
                            max_iterations=200, tenure=20)
    assert result["iterations"] == 200 and result["tabu_overrides"] > 0


def test_stagnation_restart_keeps_feasibility():
    t = inst.load_instance("tiny-n9")
    dist = utils.distance_matrix(t)
    start, how = cw.initial_solution(t, dist)
    result = ts.tabu_search(t, dist, seed=1, time_limit=None, initial_routes=start,
                            max_iterations=300, stagnation_limit=20)
    assert result["restarts"] > 0
    assert utils.check_solution(result["routes"], t, result["cost"])[0]


def test_duplicate_rejection_terminates_on_tiny_problem():
    h = small_instance([(500, 500), (600, 500), (700, 500), (650, 600)], [0, 1, 1, 1], 10, 2)
    dist = utils.distance_matrix(h)
    result = ga.genetic_algorithm(h, dist, seed=1, time_limit=5, pop_size=50, max_generations=20)
    assert result["generations"] == 20 and result["time"] < 5
    assert utils.check_solution(result["routes"], h, result["cost"])[0]


def test_time_budget_is_respected():
    instance, dist = a32()
    start, how = cw.initial_solution(instance, dist)
    for run in (lambda: ga.genetic_algorithm(instance, dist, 1, 1.0, initial_routes=start),
                lambda: ga.genetic_algorithm(instance, dist, 1, 1.0, initial_routes=start, memetic=True),
                lambda: ts.tabu_search(instance, dist, 1, 1.0, start)):
        result = run()
        assert 0.99 <= result["time"] < 1.3, result["time"]


def test_reproducible_with_fixed_iteration_limits():
    instance, dist = a32()
    start, how = cw.initial_solution(instance, dist)
    a = ts.tabu_search(instance, dist, 7, None, start, max_iterations=60)
    b = ts.tabu_search(instance, dist, 7, None, start, max_iterations=60)
    assert a["routes"] == b["routes"] and a["cost"] == b["cost"]
    g1 = ga.genetic_algorithm(instance, dist, 7, None, initial_routes=start, max_generations=8)
    g2 = ga.genetic_algorithm(instance, dist, 7, None, initial_routes=start, max_generations=8)
    assert g1["routes"] == g2["routes"] and g1["cost"] == g2["cost"]


def test_memetic_and_plain_ga_are_separate():
    instance, dist = a32()
    start, how = cw.initial_solution(instance, dist)
    plain = ga.genetic_algorithm(instance, dist, 2, None, initial_routes=start, max_generations=5)
    memetic = ga.memetic_genetic_algorithm(instance, dist, 2, None, initial_routes=start, max_generations=5)
    assert plain["config"]["memetic"] is False and memetic["config"]["memetic"] is True
    for result in (plain, memetic):
        assert utils.check_solution(result["routes"], instance, result["cost"])[0]


def test_raw_clarke_wright_is_not_reported_as_feasible():
    import experiments
    instance = inst.load_instance("A-n45-k6")
    dist = utils.distance_matrix(instance)
    result = experiments.run_algorithm("CW", instance, dist, None, 0, None, experiments.tuned_params())
    feasible, message = experiments.validate(result, instance)
    assert len(result["routes"]) == 7 and not feasible and "K" in message


def test_experiment_runner_is_resumable():
    import experiments, tempfile
    old = experiments.RESULTS_DIR
    experiments.RESULTS_DIR = tempfile.mkdtemp()
    try:
        first = experiments.execute("t", "tiny-n7", "TS", 5, 0.2)
        second = experiments.execute("t", "tiny-n7", "TS", 5, 0.2)
        assert first is not None and second is None
        assert len(experiments.read_rows("t")) == 1
        assert experiments.read_rows("t")[0]["feasible"] == "1"
    finally:
        experiments.RESULTS_DIR = old


def test_cliffs_delta_sign_and_interpretation():
    """Regression test (bug found 2026-12-05: the sign was inverted, so stats.csv named the
    WORSE algorithm as better). Standard definition: delta = P(a > b) - P(a < b)."""
    import analysis
    low, high = [1, 2, 3], [10, 11, 12]
    assert analysis.cliffs_delta(low, high) == -1.0          # a always lower -> -1
    assert analysis.cliffs_delta(high, low) == 1.0
    assert analysis.cliffs_delta([1, 2], [1, 2]) == 0.0
    assert analysis.magnitude(-1.0) == "large" and analysis.magnitude(0.1) == "negligible"


# ------------------------------------------------------------------ tiny runner

if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items())
             if name.startswith("test_") and callable(f)]
    passed = failed = todo = 0
    for name, f in tests:
        try:
            f()
            print("PASS ", name); passed += 1
        except NotImplementedError as e:
            print("TODO ", name, "-", e); todo += 1
        except Exception as e:
            print("FAIL ", name, "-", type(e).__name__, e); failed += 1
    print(f"\n{passed} passed, {failed} failed, {todo} not implemented yet")
