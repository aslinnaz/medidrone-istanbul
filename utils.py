"""
utils.py - distances, solution cost, the independent feasibility checker and
small route statistics used by the experiments and the app.

Solution format used by EVERY algorithm:
    routes = [[3, 7, 1], [2, 5], ...]   # customer indices only, depot 0 is implicit
    Each route means 0 -> 3 -> 7 -> 1 -> 0 (it starts and ends at the depot).
"""

import math


def side(x, border_x=500):
    """'EU' if x < border_x else 'AS'. The depot (x = 500) is on the Asian side."""
    return "EU" if x < border_x else "AS"


def euclidean(instance, i, j):
    (x1, y1), (x2, y2) = instance["coords"][i], instance["coords"][j]
    return math.hypot(x1 - x2, y1 - y2)


def crosses(instance, i, j):
    """True if the flight i -> j crosses the Bosphorus (endpoints on different sides)."""
    border = instance.get("border_x", 500)
    return side(instance["coords"][i][0], border) != side(instance["coords"][j][0], border)


def distance(instance, i, j):
    """Distance computed from coordinates.
    CVRPLIB: TSPLIB nint = int(e + 0.5). MediDrone: Euclidean + P if the flight crosses."""
    if i == j:
        return 0
    e = euclidean(instance, i, j)
    if instance["rounded"]:
        return int(e + 0.5)
    if crosses(instance, i, j):
        e += instance["penalty"]
    return e


def distance_matrix(instance):
    """(n+1) x (n+1) list of lists, built once: O(n^2) time and memory."""
    size = len(instance["coords"])
    return [[distance(instance, i, j) for j in range(size)] for i in range(size)]


def route_cost(route, dist):
    if not route:
        return 0
    cost = dist[0][route[0]] + dist[route[-1]][0]
    for a, b in zip(route, route[1:]):
        cost += dist[a][b]
    return cost


def solution_cost(routes, dist):
    return sum(route_cost(r, dist) for r in routes)


def route_load(route, demands):
    return sum(demands[c] for c in route)


def check_solution(routes, instance, reported_cost, tolerance=1e-6):
    """INDEPENDENT feasibility checker -> (True, "ok") or (False, reason).

    It never uses a distance matrix or any algorithm code: the cost is recomputed
    from the coordinates, so a wrong matrix or delta formula cannot hide.
    """
    n = len(instance["coords"]) - 1
    demands, capacity = instance["demands"], instance["capacity"]

    if routes is None or not isinstance(routes, list):
        return False, "no solution"
    for r in routes:
        if not isinstance(r, list) or len(r) == 0:
            return False, "empty or malformed route"
    seen = [0] * (n + 1)
    for r in routes:
        for c in r:
            if not isinstance(c, int) or isinstance(c, bool):
                return False, f"customer id {c!r} is not an integer"
            if c == 0:
                return False, "depot appears inside a route"
            if c < 0 or c > n:
                return False, f"unknown customer {c}"
            seen[c] += 1
    missing = [c for c in range(1, n + 1) if seen[c] == 0]
    duplicated = [c for c in range(1, n + 1) if seen[c] > 1]
    if missing:
        return False, f"missing customers {missing[:5]}"
    if duplicated:
        return False, f"customers visited more than once {duplicated[:5]}"
    for k, r in enumerate(routes):
        load = sum(demands[c] for c in r)
        if load > capacity:
            return False, f"route {k} load {load} > capacity {capacity}"
    if len(routes) > instance["K"]:
        return False, f"{len(routes)} routes > K = {instance['K']}"
    cost = 0
    for r in routes:
        path = [0] + r + [0]
        for a, b in zip(path, path[1:]):
            cost += distance(instance, a, b)
    if reported_cost is None or not math.isfinite(reported_cost) or abs(cost - reported_cost) > tolerance:
        return False, f"reported cost {reported_cost} != recomputed cost {cost}"
    return True, "ok"


def count_crossing_routes(routes, instance):
    """Number of routes with at least one Bosphorus crossing (depot legs included)."""
    total = 0
    for r in routes:
        path = [0] + r + [0]
        if any(crosses(instance, a, b) for a, b in zip(path, path[1:])):
            total += 1
    return total


def count_crossing_edges(routes, instance):
    total = 0
    for r in routes:
        path = [0] + r + [0]
        total += sum(1 for a, b in zip(path, path[1:]) if crosses(instance, a, b))
    return total


def euclidean_length(routes, instance):
    """Pure flight distance (no penalty, no rounding) - used in the Bosphorus study."""
    total = 0.0
    for r in routes:
        path = [0] + r + [0]
        total += sum(euclidean(instance, a, b) for a, b in zip(path, path[1:]))
    return total


def route_details(routes, instance):
    """One dict per route for tables and the app (all values recomputed from coordinates)."""
    details = []
    for k, r in enumerate(routes):
        path = [0] + r + [0]
        load = route_load(r, instance["demands"])
        details.append({
            "route": k + 1,
            "customers": list(r),
            "stops": len(r),
            "load": load,
            "capacity": instance["capacity"],
            "remaining": instance["capacity"] - load,
            "utilization": load / instance["capacity"],
            "distance": sum(distance(instance, a, b) for a, b in zip(path, path[1:])),
            "crossings": sum(1 for a, b in zip(path, path[1:]) if crosses(instance, a, b)),
        })
    return details


def giant_tour(routes):
    """Concatenate routes into one permutation (GA seed / memetic re-encoding)."""
    return [c for r in routes for c in r]
