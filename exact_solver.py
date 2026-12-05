"""
exact_solver.py - exact optimum for tiny instances (n <= ~12) by dynamic programming.

Step 1 (Held-Karp): cheapest single route for every customer subset S whose
        demand fits in one vehicle.            O(2^n * n^2) time, O(2^n * n) memory
Step 2 (set partition): best way to cover all customers with at most K such
        routes.                                O(K * 3^n) time,  O(K * 2^n) memory
Subsets are bitmasks: customer i (1..n) is bit (i - 1).
"""

import math


def best_route_per_subset(instance, dist):
    """Return (route_cost, route_order): dicts mask -> cost / customer list,
    only for masks whose total demand is <= Q."""
    n = len(instance["coords"]) - 1
    demands, capacity = instance["demands"], instance["capacity"]
    full = 1 << n

    load = [0] * full
    for mask in range(1, full):
        low = (mask & -mask).bit_length() - 1
        load[mask] = load[mask & (mask - 1)] + demands[low + 1]

    INF = math.inf
    # H[mask][last] = cheapest path 0 -> all of mask, ending at customer last+1
    H = [[INF] * n for _ in range(full)]
    parent = [[-1] * n for _ in range(full)]
    for i in range(n):
        H[1 << i][i] = dist[0][i + 1]
    for mask in range(1, full):
        if load[mask] > capacity:
            continue
        for last in range(n):
            if not (mask >> last) & 1 or mask == 1 << last:
                continue
            previous_mask = mask ^ (1 << last)
            best, best_prev = INF, -1
            for prev in range(n):
                if (previous_mask >> prev) & 1 and H[previous_mask][prev] < INF:
                    value = H[previous_mask][prev] + dist[prev + 1][last + 1]
                    if value < best:
                        best, best_prev = value, prev
            H[mask][last] = best
            parent[mask][last] = best_prev

    route_cost, route_order = {}, {}
    for mask in range(1, full):
        if load[mask] > capacity:
            continue
        best, best_last = INF, -1
        for last in range(n):
            if (mask >> last) & 1 and H[mask][last] + dist[last + 1][0] < best:
                best, best_last = H[mask][last] + dist[last + 1][0], last
        order, current, last = [], mask, best_last
        while last != -1:
            order.append(last + 1)
            previous = parent[current][last]
            current ^= 1 << last
            last = previous
        route_cost[mask] = best
        route_order[mask] = order[::-1]
    return route_cost, route_order


def solve_exact(instance, dist):
    """Return (optimal_cost, routes) using at most K routes, or (inf, None)."""
    n = len(instance["coords"]) - 1
    K = instance["K"]
    route_cost, route_order = best_route_per_subset(instance, dist)
    full = (1 << n) - 1

    # best[k][mask] = (cost, chosen subset) for serving mask with exactly k routes
    best = [{0: (0, 0)}]
    for k in range(1, K + 1):
        layer = {}
        previous = best[k - 1]
        for mask in range(1, full + 1):
            lowest = mask & -mask
            best_value, best_sub = math.inf, 0
            sub = mask
            while sub:
                # the subset containing the lowest customer: every partition counted once
                if sub & lowest and sub in route_cost and (mask ^ sub) in previous:
                    value = route_cost[sub] + previous[mask ^ sub][0]
                    if value < best_value:
                        best_value, best_sub = value, sub
                sub = (sub - 1) & mask
            if best_sub:
                layer[mask] = (best_value, best_sub)
        best.append(layer)

    candidates = [k for k in range(1, K + 1) if full in best[k]]
    if not candidates:
        return math.inf, None
    k = min(candidates, key=lambda c: best[c][full][0])
    cost = best[k][full][0]
    routes, mask = [], full
    while k > 0:
        sub = best[k][mask][1]
        routes.append(route_order[sub])
        mask ^= sub
        k -= 1
    return cost, routes
