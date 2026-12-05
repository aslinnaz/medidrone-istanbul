"""
tabu_search.py - Tabu Search on a route-based solution.
Objective searched:  f = distance + lam * total_overload,
    total_overload = sum over routes of max(0, load - Q).
Only solutions with total_overload == 0 can become the reported best.

Moves (relocate/swap only between DIFFERENT routes, so the neighbours a, b, c, e
in the formulas are never the moved customers themselves):
    ("relocate", r1, p1, r2, p2)  move u = routes[r1][p1] into route r2 before position p2
    ("swap", r1, p1, r2, p2)      exchange u = routes[r1][p1] and v = routes[r2][p2]
    ("two_opt", r, i, j)          reverse routes[r][i..j], i < j, but NOT the whole
                                  route: with symmetric distances that is a no-op.
No move creates a route, so the number of routes never exceeds the start (<= K).

Tabu attribute: deleted ARCS. A move is tabu if it would re-add an arc deleted
in the last `tenure` iterations. Aspiration: allowed anyway if it gives a feasible
solution better than the best feasible one found so far.
Per iteration: O(n^2) moves, each evaluated in O(1) -> O(n^2) time, O(n + |tabu|) memory.
"""

import copy
import math
import random
import time

import utils


def overload(load, capacity):
    return load - capacity if load > capacity else 0


def penalized_cost(routes, instance, dist, lam):
    """distance + lam * total overload, recomputed from scratch (used by tests)."""
    capacity, demands = instance["capacity"], instance["demands"]
    return (utils.solution_cost(routes, dist)
            + lam * sum(overload(utils.route_load(r, demands), capacity) for r in routes))


def neighbours(route, p):
    """(previous, next) node of position p, depot 0 at the ends."""
    prev = route[p - 1] if p > 0 else 0
    nxt = route[p + 1] if p < len(route) - 1 else 0
    return prev, nxt


def insertion_neighbours(route, p):
    """Nodes between which a customer inserted at position p would sit."""
    prev = route[p - 1] if p > 0 else 0
    nxt = route[p] if p < len(route) else 0
    return prev, nxt


def relocate_delta(routes, r1, p1, r2, p2, dist):
    u = routes[r1][p1]
    a, b = neighbours(routes[r1], p1)
    c, e = insertion_neighbours(routes[r2], p2)
    return (dist[a][b] - dist[a][u] - dist[u][b]) + (dist[c][u] + dist[u][e] - dist[c][e])


def swap_delta(routes, r1, p1, r2, p2, dist):
    u, v = routes[r1][p1], routes[r2][p2]
    a, b = neighbours(routes[r1], p1)
    c, e = neighbours(routes[r2], p2)
    return (dist[a][v] + dist[v][b] - dist[a][u] - dist[u][b]
            + dist[c][u] + dist[u][e] - dist[c][v] - dist[v][e])


def two_opt_delta(route, i, j, dist):
    a = route[i - 1] if i > 0 else 0
    b = route[j + 1] if j < len(route) - 1 else 0
    return dist[a][route[j]] + dist[route[i]][b] - dist[a][route[i]] - dist[route[j]][b]


def distance_delta(routes, move, dist):
    if move[0] == "relocate":
        return relocate_delta(routes, move[1], move[2], move[3], move[4], dist)
    if move[0] == "swap":
        return swap_delta(routes, move[1], move[2], move[3], move[4], dist)
    return two_opt_delta(routes[move[1]], move[2], move[3], dist)


def overload_delta(loads, move, routes, demands, capacity):
    """Change of total overload in O(1) from the cached route loads."""
    if move[0] == "two_opt":
        return 0
    _, r1, p1, r2, p2 = move
    u = routes[r1][p1]
    L1, L2 = loads[r1], loads[r2]
    if move[0] == "relocate":
        new1, new2 = L1 - demands[u], L2 + demands[u]
    else:
        v = routes[r2][p2]
        new1, new2 = L1 - demands[u] + demands[v], L2 - demands[v] + demands[u]
    return (overload(new1, capacity) - overload(L1, capacity)
            + overload(new2, capacity) - overload(L2, capacity))


def generate_moves(routes):
    """All neighbourhood moves. Whole-route 2-opt reversals are excluded."""
    for r1, route1 in enumerate(routes):
        for p1 in range(len(route1)):
            for r2, route2 in enumerate(routes):
                if r2 == r1:
                    continue
                for p2 in range(len(route2) + 1):
                    yield ("relocate", r1, p1, r2, p2)
                if r2 > r1:
                    for p2 in range(len(route2)):
                        yield ("swap", r1, p1, r2, p2)
        last = len(route1) - 1
        for i in range(len(route1)):
            for j in range(i + 1, len(route1)):
                if i == 0 and j == last:
                    continue                      # whole-route reversal = no-op
                yield ("two_opt", r1, i, j)


def _arc(x, y):
    return (x, y) if x < y else (y, x)


def added_arcs(routes, move):
    """Arcs the move would ADD (before applying it). (0, 0) is ignored."""
    if move[0] == "two_opt":
        _, r, i, j = move
        route = routes[r]
        a = route[i - 1] if i > 0 else 0
        b = route[j + 1] if j < len(route) - 1 else 0
        return [_arc(a, route[j]), _arc(route[i], b)]
    _, r1, p1, r2, p2 = move
    u = routes[r1][p1]
    a, b = neighbours(routes[r1], p1)
    if move[0] == "relocate":
        c, e = insertion_neighbours(routes[r2], p2)
        arcs = [_arc(a, b), _arc(c, u), _arc(u, e)]
    else:
        v = routes[r2][p2]
        c, e = neighbours(routes[r2], p2)
        arcs = [_arc(a, v), _arc(v, b), _arc(c, u), _arc(u, e)]
    return [arc for arc in arcs if arc != (0, 0)]


def apply_move(routes, move):
    """Apply in place; delete an emptied route. Returns the DELETED arcs."""
    if move[0] == "two_opt":
        _, r, i, j = move
        route = routes[r]
        a = route[i - 1] if i > 0 else 0
        b = route[j + 1] if j < len(route) - 1 else 0
        deleted = [_arc(a, route[i]), _arc(route[j], b)]
        route[i:j + 1] = route[i:j + 1][::-1]
        return deleted
    _, r1, p1, r2, p2 = move
    u = routes[r1][p1]
    a, b = neighbours(routes[r1], p1)
    if move[0] == "relocate":
        c, e = insertion_neighbours(routes[r2], p2)
        deleted = [_arc(a, u), _arc(u, b), _arc(c, e)]
        routes[r1].pop(p1)
        routes[r2].insert(p2, u)
        if not routes[r1]:
            routes.pop(r1)
    else:
        v = routes[r2][p2]
        c, e = neighbours(routes[r2], p2)
        deleted = [_arc(a, u), _arc(u, b), _arc(c, v), _arc(v, e)]
        routes[r1][p1], routes[r2][p2] = v, u
    return [arc for arc in deleted if arc != (0, 0)]


def is_tabu(arcs, tabu_until, iteration):
    """True if any arc is still forbidden at this iteration (expired entries are free)."""
    return any(tabu_until.get(arc, -1) > iteration for arc in arcs)


def aspiration(current_dist, d_dist, current_over, d_over, best_cost):
    """A tabu move is still allowed if it yields a FEASIBLE new overall best."""
    return current_over + d_over == 0 and current_dist + d_dist < best_cost - 1e-9


def update_lambda(lam, feasible_count, period, lam_min, lam_max):
    """Adaptive penalty: mostly infeasible -> stronger penalty, else weaker."""
    if feasible_count < period / 2:
        lam *= 1.5
    else:
        lam /= 1.5
    return min(lam_max, max(lam_min, lam))


def tabu_search(instance, dist, seed, time_limit, initial_routes, tenure=20,
                max_iterations=None, lambda_period=100, stagnation_limit=2000,
                progress=None, progress_interval=0.5):
    """Returns a result dict; "cost" is math.inf and "routes" None if no feasible
    solution was found (never hidden)."""
    rng = random.Random(seed)
    start = time.perf_counter()
    demands, capacity = instance["demands"], instance["capacity"]

    routes = copy.deepcopy(initial_routes)
    loads = [utils.route_load(r, demands) for r in routes]
    current_dist = utils.solution_cost(routes, dist)
    current_over = sum(overload(x, capacity) for x in loads)
    lam0 = max(max(row) for row in dist) / 10
    lam = lam0

    best_cost = current_dist if current_over == 0 else math.inf
    best_routes = copy.deepcopy(routes) if current_over == 0 else None
    history = [(0.0, best_cost)] if current_over == 0 else []
    tabu_until = {}
    iteration = 0
    feasible_count = 0
    last_improvement = 0
    restarts = 0
    tabu_overrides = 0
    last_report = -1.0

    def elapsed():
        return time.perf_counter() - start

    while max_iterations is None or iteration < max_iterations:
        if time_limit is not None and elapsed() >= time_limit:
            break
        best_move, best_value, best_dd, best_do, ties = None, math.inf, 0, 0, 0
        fallback, fallback_value = None, math.inf     # best TABU move, used only if
        for move in generate_moves(routes):           # every move is tabu (small n)
            d_dist = distance_delta(routes, move, dist)
            d_over = overload_delta(loads, move, routes, demands, capacity)
            value = d_dist + lam * d_over
            if value > best_value + 1e-9:
                continue                              # cannot be the chosen move
            if (not aspiration(current_dist, d_dist, current_over, d_over, best_cost)
                    and is_tabu(added_arcs(routes, move), tabu_until, iteration)):
                if value < fallback_value:
                    fallback, fallback_value = (move, d_dist, d_over), value
                continue
            if value < best_value - 1e-9:
                best_move, best_value, best_dd, best_do, ties = move, value, d_dist, d_over, 1
            else:                                     # tie: pick uniformly at random
                ties += 1
                if rng.random() < 1.0 / ties:
                    best_move, best_dd, best_do = move, d_dist, d_over
        if best_move is None:
            if fallback is None:
                break                                 # no move exists at all
            best_move, best_dd, best_do = fallback    # all tabu: take the best tabu move
            tabu_overrides += 1

        for arc in apply_move(routes, best_move):
            tabu_until[arc] = iteration + tenure
        if best_move[0] != "two_opt":
            loads = [utils.route_load(r, demands) for r in routes]   # O(n)
        current_dist += best_dd
        current_over += best_do
        iteration += 1

        if current_over == 0:
            feasible_count += 1
            if current_dist < best_cost - 1e-9:
                best_cost = current_dist
                best_routes = copy.deepcopy(routes)
                history.append((elapsed(), best_cost))
                last_improvement = iteration

        if iteration % lambda_period == 0:
            lam = update_lambda(lam, feasible_count, lambda_period, lam0 / 10, lam0 * 100)
            feasible_count = 0
            # re-synchronise the incrementally updated objective (no float drift)
            current_dist = utils.solution_cost(routes, dist)
            current_over = sum(overload(x, capacity) for x in loads)

        if (stagnation_limit and best_routes is not None
                and iteration - last_improvement >= stagnation_limit):
            routes = copy.deepcopy(best_routes)       # restart from the best solution
            loads = [utils.route_load(r, demands) for r in routes]
            current_dist, current_over = best_cost, 0
            tabu_until = {}
            last_improvement = iteration
            restarts += 1

        if progress is not None and elapsed() - last_report >= progress_interval:
            last_report = elapsed()
            progress({"iteration": iteration, "elapsed": last_report, "best_cost": best_cost,
                      "best_routes": best_routes, "history": list(history)})

    return {
        "routes": best_routes,
        "cost": best_cost,
        "feasible": best_routes is not None,
        "history": history,
        "iterations": iteration,
        "time": elapsed(),
        "final_lambda": lam,
        "restarts": restarts,
        "tabu_overrides": tabu_overrides,
        "config": {"tenure": tenure, "lambda_period": lambda_period,
                   "stagnation_limit": stagnation_limit, "lambda0": lam0},
    }
