"""
instance.py - reading CVRPLIB benchmarks and generating our own instances.

Shared data format used by EVERY module:

    instance = {
        "name":      "A-n32-k5",
        "coords":    [(x0, y0), (x1, y1), ...],   # index 0 is the depot
        "demands":   [0, q1, q2, ..., qn],        # demands[0] = 0
        "capacity":  Q,
        "K":         K,                           # maximum number of vehicles
        "rounded":   True/False,                  # True only for CVRPLIB files
        "penalty":   0 or 150,                    # Bosphorus crossing penalty P
        "border_x":  500,                         # x < 500 Europe, x >= 500 Asia
        "seed":      None or int,                 # generator seed (generated only)
    }
    n (number of customers) = len(coords) - 1
"""

import csv
import json
import math
import os
import random

TEAM_SEED = 11461           # 6976 + 1639 + 2846 (last four digits of our IDs)
BORDER_X = 500              # Bosphorus line
BOSPHORUS_PENALTY = 150

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_DIR = os.path.join(ROOT, "data", "benchmarks")
GENERATED_DIR = os.path.join(ROOT, "data", "generated")

BENCHMARKS = ["A-n32-k5", "A-n45-k6", "A-n60-k9", "A-n80-k10"]
TINY = ["tiny-n7", "tiny-n8", "tiny-n9"]


# ---------------------------------------------------------------- CVRPLIB files

def read_cvrplib(path):
    """Read a CVRPLIB .vrp file (EUC_2D) and return an instance dict.

    File node ids start at 1 and the depot is id 1, so our index = id - 1.
    The COMMENT line is ignored on purpose: in our copies it contains outdated
    reference values (1408 for A-n60-k9, 1764 for A-n80-k10); see bks.csv.
    """
    name = None
    capacity = None
    section = None
    coords = {}
    demands = {}
    depots = []
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line == "EOF":
                break
            if line.endswith("SECTION"):
                section = line
                continue
            if ":" in line and not line[0].isdigit():          # "KEY : value"
                key, value = [s.strip() for s in line.split(":", 1)]
                if key == "NAME":
                    name = value
                elif key == "CAPACITY":
                    capacity = int(value)
                elif key == "EDGE_WEIGHT_TYPE" and value != "EUC_2D":
                    raise ValueError(f"only EUC_2D is supported, got {value}")
                continue
            parts = line.split()
            if section == "NODE_COORD_SECTION":
                coords[int(parts[0]) - 1] = (float(parts[1]), float(parts[2]))
            elif section == "DEMAND_SECTION":
                demands[int(parts[0]) - 1] = int(parts[1])
            elif section == "DEPOT_SECTION" and int(parts[0]) != -1:
                depots.append(int(parts[0]) - 1)

    if depots != [0]:
        raise ValueError(f"expected the depot to be node 1, got {depots}")
    size = len(coords)
    instance = {
        "name": name,
        "coords": [coords[i] for i in range(size)],
        "demands": [demands[i] for i in range(size)],
        "capacity": capacity,
        "K": int(name.split("-k")[1]),
        "rounded": True,
        "penalty": 0,
        "border_x": BORDER_X,
        "seed": None,
    }
    return instance


def read_solution(path):
    """Read a CVRPLIB solution file -> (routes, cost).

    Customer numbers in .sol files already use depot = 0 numbering
    (solution customer c == file node id c + 1 == our index c).
    """
    routes = []
    cost = None
    with open(path) as f:
        for line in f:
            text = line.strip()
            if text.lower().startswith("route"):
                routes.append([int(c) for c in text.split(":", 1)[1].split()])
            elif text.lower().startswith("cost"):
                cost = int(float(text.split()[1]))
    return routes, cost


def read_bks():
    """data/benchmarks/bks.csv -> {instance_name: bks_value}."""
    with open(os.path.join(BENCHMARK_DIR, "bks.csv")) as f:
        return {row["instance"]: int(row["bks"]) for row in csv.DictReader(f)}


# ---------------------------------------------------------------- generation

def _clamp(value, low=0.0, high=1000.0):
    return max(low, min(high, value))


def generate_instance(name, n, seed, capacity, clustered=True):
    """Generate a MediDrone-style instance. Deterministic for a given seed.

    Order of random calls (never change it, or the instance changes):
    cluster count, cluster centres, clustered customers, random customers, demands.
    """
    rng = random.Random(seed)
    coords = [(500.0, 500.0)]                       # depot; x = 500 -> Asian side

    if clustered:
        num_clusters = rng.randint(4, 6)
        centres = []
        for c in range(num_clusters):               # alternate sides: both get clusters
            if c % 2 == 0:
                x = rng.uniform(100, 400)           # Europe
            else:
                x = rng.uniform(600, 900)           # Asia
            centres.append((x, rng.uniform(100, 900)))
        num_random = round(0.2 * n)
        for _ in range(n - num_random):
            cx, cy = centres[rng.randrange(num_clusters)]
            x = round(_clamp(rng.gauss(cx, 50)), 2)
            y = round(_clamp(rng.gauss(cy, 50)), 2)
            coords.append((x, y))
        for _ in range(num_random):
            coords.append((round(rng.uniform(0, 1000), 2), round(rng.uniform(0, 1000), 2)))
    else:
        for _ in range(n):
            coords.append((round(rng.uniform(0, 1000), 2), round(rng.uniform(0, 1000), 2)))

    demands = [0] + [rng.randint(1, 30) for _ in range(n)]
    total = sum(demands)
    return {
        "name": name,
        "coords": coords,
        "demands": demands,
        "capacity": capacity,
        "K": -(-total // capacity) + 1,             # ceil(total / Q) + 1
        "rounded": False,
        "penalty": BOSPHORUS_PENALTY,
        "border_x": BORDER_X,
        "seed": seed,
    }


def first_fit_decreasing(demands, capacity):
    """Number of bins First-Fit-Decreasing needs for demands[1:].
    Used as a feasibility CERTIFICATE: FFD <= K proves a K-vehicle packing exists."""
    bins = []
    for q in sorted(demands[1:], reverse=True):
        for b in range(len(bins)):
            if bins[b] + q <= capacity:
                bins[b] += q
                break
        else:
            bins.append(q)
    return len(bins)


def generate_tiny_instance(n, seed):
    """Tiny instance (Q = 50, uniform customers) that needs >= 2 vehicles and is
    provably feasible. Tries seed, seed+1, ... and stores the accepted seed."""
    capacity = 50
    for attempt in range(1000):
        instance = generate_instance(f"tiny-n{n}", n, seed + attempt, capacity, clustered=False)
        needs_several = sum(instance["demands"]) > capacity
        if needs_several and first_fit_decreasing(instance["demands"], capacity) <= instance["K"]:
            return instance
    raise RuntimeError("no suitable tiny instance found")


def validate_instance(instance):
    """Independent sanity check of an instance. Returns a list of problems (empty = valid)."""
    problems = []
    coords, demands = instance["coords"], instance["demands"]
    Q, K = instance["capacity"], instance["K"]
    if len(coords) != len(demands):
        problems.append("coords and demands have different lengths")
    if len(coords) < 2:
        problems.append("no customers")
    if demands and demands[0] != 0:
        problems.append("depot demand must be 0")
    if any((not isinstance(q, int)) or q < 1 or q > Q for q in demands[1:]):
        problems.append("every customer demand must be an integer in 1..Q")
    if K < 1:
        problems.append("K must be >= 1")
    if sum(demands) > K * Q:
        problems.append("total demand exceeds K * Q (certainly infeasible)")
    if instance["penalty"] < 0:
        problems.append("penalty must be non-negative")
    return problems


# ---------------------------------------------------------------- JSON storage

def save_instance_json(instance, path):
    with open(path, "w") as f:
        json.dump(instance, f, indent=1)


def load_instance_json(path):
    with open(path) as f:
        instance = json.load(f)
    instance["coords"] = [tuple(c) for c in instance["coords"]]
    return instance


def load_instance(name):
    """Load any instance by name.
        A-...          -> data/benchmarks/<name>.vrp
        medidrone-p0   -> medidrone with the Bosphorus penalty switched off (P = 0)
        otherwise      -> data/generated/<name>.json
    """
    if name.startswith("A-"):
        return read_cvrplib(os.path.join(BENCHMARK_DIR, name + ".vrp"))
    if name == "medidrone-p0":
        instance = load_instance_json(os.path.join(GENERATED_DIR, "medidrone.json"))
        instance["name"] = "medidrone-p0"
        instance["penalty"] = 0
        return instance
    return load_instance_json(os.path.join(GENERATED_DIR, name + ".json"))


def all_instance_names():
    return BENCHMARKS + ["medidrone", "medidrone-p0"] + TINY


def generate_all():
    """Create data/generated/medidrone.json and the three tiny instances."""
    os.makedirs(GENERATED_DIR, exist_ok=True)
    medidrone = generate_instance("medidrone", 100, TEAM_SEED, 100, clustered=True)
    instances = [medidrone] + [generate_tiny_instance(n, TEAM_SEED + n) for n in (7, 8, 9)]
    for instance in instances:
        problems = validate_instance(instance)
        if problems:
            raise ValueError(f"{instance['name']}: {problems}")
        path = os.path.join(GENERATED_DIR, instance["name"] + ".json")
        save_instance_json(instance, path)
        n = len(instance["coords"]) - 1
        print(f"{instance['name']}: n={n} seed={instance['seed']} sum_q={sum(instance['demands'])} "
              f"Q={instance['capacity']} K={instance['K']} -> {path}")


if __name__ == "__main__":
    generate_all()
