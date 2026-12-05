"""
clarke_wright.py - Clarke-Wright savings (parallel version), fleet repair and
the start solution for Tabu Search.

Complexity of clarke_wright(): O(n^2) savings, O(n^2 log n) sort, at most n-1
merges of O(n) each -> O(n^2 log n) time, O(n^2) memory (savings list + matrix).
"""

import utils


def compute_savings(dist, n):
    """(saving, i, j) for 1 <= i < j <= n, largest saving first, ties by (i, j)."""
    savings = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            savings.append((dist[0][i] + dist[0][j] - dist[i][j], i, j))
    savings.sort(key=lambda s: (-s[0], s[1], s[2]))
    return savings


def clarke_wright(instance, dist):
    """Classical CW. Returns the RAW routes; their number may exceed K."""
    n = len(instance["coords"]) - 1
    demands, capacity = instance["demands"], instance["capacity"]
    routes = {i: [i] for i in range(1, n + 1)}       # route id -> customers
    route_of = {i: i for i in range(1, n + 1)}       # customer -> route id
    load = {i: demands[i] for i in range(1, n + 1)}

    for saving, i, j in compute_savings(dist, n):
        if saving < 0:          # rounded benchmark distances can give -1
            break
        ri, rj = route_of[i], route_of[j]
        if ri == rj or load[ri] + load[rj] > capacity:
            continue
        a, b = routes[ri], routes[rj]
        if i not in (a[0], a[-1]) or j not in (b[0], b[-1]):
            continue            # interior customers cannot be linked
        if a[-1] != i:
            a.reverse()         # make i the last customer of its route
        if b[0] != j:
            b.reverse()         # make j the first customer of its route
        routes[ri] = a + b
        load[ri] += load[rj]
        for c in b:
            route_of[c] = ri
        del routes[rj], load[rj]
    return list(routes.values())


def repair_fleet(routes, instance, dist):
    """Remove routes (smallest load first) by cheapest feasible insertion of their
    customers into the other routes. Returns <= K routes, or None if it fails."""
    demands, capacity = instance["demands"], instance["capacity"]
    routes = [list(r) for r in routes]
    while len(routes) > instance["K"]:
        victim_index = min(range(len(routes)),
                           key=lambda k: (utils.route_load(routes[k], demands),
                                          utils.route_cost(routes[k], dist)))
        victim = routes.pop(victim_index)
        for u in sorted(victim, key=lambda c: -demands[c]):
            best = None
            for k, r in enumerate(routes):
                if utils.route_load(r, demands) + demands[u] > capacity:
                    continue
                path = [0] + r + [0]
                for p in range(len(r) + 1):
                    a, b = path[p], path[p + 1]
                    delta = dist[a][u] + dist[u][b] - dist[a][b]
                    if best is None or delta < best[0]:
                        best = (delta, k, p)
            if best is None:
                return None
            routes[best[1]].insert(best[2], u)
    return routes


def initial_solution(instance, dist):
    """Start solution for TS -> (routes, how), how in {"cw", "cw+repair", "cw+split"}.
    The routes never exceed K; only in the "cw+split" case some routes may be
    overloaded, which the penalty term of Tabu Search then removes."""
    raw = clarke_wright(instance, dist)
    if len(raw) <= instance["K"]:
        return raw, "cw"
    repaired = repair_fleet(raw, instance, dist)
    if repaired is not None:
        return repaired, "cw+repair"
    import genetic_algorithm as ga         
    lam = max(max(row) for row in dist) / 10
    value, routes, over = ga.split(utils.giant_tour(raw), instance, dist, lam)
    if routes is None:
        raise ValueError("no start solution with at most K routes found")
    return routes, "cw+split"
