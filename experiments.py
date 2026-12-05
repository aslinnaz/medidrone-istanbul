"""
experiments.py - runs every experiment of the report and stores the RAW results.

PROTOCOL 
    Seeds         SEEDS = 11461 .. 11470 (evaluation), TUNING_SEEDS = 90001 .. 90005
                  (tuning only, never reused for evaluation). Every row records its seed.
    Algorithms    CW (deterministic, run once), GA, MGA (memetic GA), TS.
    Budgets       equal wall-clock budget for GA, MGA and TS: 10 s on every main
                  instance and in the mutation and Bosphorus studies; tiny instances 2 s;
                  tuning 15 s (separate pre-study). The 10 s value was chosen on
                  2026-12-05 from convergence evidence (results/pilot_budget/README.md):
                  most improvement happens in the first 10 s. The assignment's 30/60 s
                  are examples, not requirements.
    Runs          strictly one after another in one process (no parallel runs).
    Validation    every solution is checked by utils.check_solution BEFORE it is
                  written. An infeasible or failed run is written as such (feasible=0),
                  never dropped or repaired.
    Tuning        only on A-n32-k5 with the tuning seeds (`tune`), result frozen in
                  results/tuned_params.json and read by all later experiments.
    Resuming      a run whose (experiment, instance, algorithm, variant, seed) is
                  already in the CSV is skipped, so an interrupted experiment can
                  simply be started again.

OUTPUT (results/)
    runs_<experiment>.csv              one row per run (raw data)
    solutions_<experiment>.jsonl       routes + convergence history of every run
    tuned_params.json, hardware.txt, complexity.csv
"""

import copy
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import time

import instance as inst
import utils
import clarke_wright as cw
import exact_solver as ex
import genetic_algorithm as ga
import tabu_search as ts

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
SEEDS = [11461 + r for r in range(10)]
TUNING_SEEDS = [90001 + r for r in range(5)]
BUDGET_SCALE = 1.0                      # 1.0 = academic mode; smaller in smoke mode

MAIN_INSTANCES = ["A-n32-k5", "A-n45-k6", "A-n60-k9", "A-n80-k10", "medidrone"]
TINY_INSTANCES = ["tiny-n7", "tiny-n8", "tiny-n9"]
METAHEURISTICS = ["GA", "MGA", "TS"]
COMPLEXITY_SIZES = [25, 50, 100, 200]

DEFAULT_GA = {"pop_size": 50, "crossover_rate": 0.9, "mutation_rate": 0.2,
              "elite_count": 2, "mutation": "swap", "init_sweep_fraction": 0.5}
DEFAULT_TS = {"tenure": 20}

FIELDS = ["experiment", "instance", "algorithm", "variant", "seed", "budget_s",
          "feasible", "check", "cost", "reference", "reference_type", "gap_pct",
          "num_routes", "K", "time_s", "iterations", "start", "config", "timestamp"]


def configure(smoke=False):
    """Smoke mode: 2 seeds, tiny budgets, separate folder (never mixes with real results)."""
    global RESULTS_DIR, SEEDS, TUNING_SEEDS, BUDGET_SCALE, COMPLEXITY_SIZES
    if smoke:
        RESULTS_DIR = os.path.join(ROOT, "results", "smoke")
        SEEDS = SEEDS[:2]
        TUNING_SEEDS = TUNING_SEEDS[:2]
        BUDGET_SCALE = 0.05
        COMPLEXITY_SIZES = [25, 50]
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------- parameters

def tuned_params():
    """GA and TS parameters: defaults, overwritten by results/tuned_params.json if present."""
    params = {"GA": dict(DEFAULT_GA), "TS": dict(DEFAULT_TS)}
    path = os.path.join(RESULTS_DIR, "tuned_params.json")
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        params["GA"].update(saved.get("GA", {}))
        params["TS"].update(saved.get("TS", {}))
    return params


MAIN_BUDGET_S = 10.0


def time_budget(n):
    """Equal wall-clock budget per run (the same for every n; see the PROTOCOL above)."""
    return MAIN_BUDGET_S * BUDGET_SCALE


# ---------------------------------------------------------------- reference values

def reference_value(instance_name):
    """(value, type): BKS for benchmarks, exact optimum for tiny, None for MediDrone."""
    bks = inst.read_bks()
    if instance_name in bks:
        return bks[instance_name], "BKS"
    path = os.path.join(RESULTS_DIR, "tiny_exact.csv")
    if instance_name.startswith("tiny") and os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["instance"] == instance_name:
                    return float(row["optimum"]), "exact optimum"
    return None, "none (best observed only)"


# ---------------------------------------------------------------- running one algorithm

def run_algorithm(name, instance, dist, seed, budget, start_routes, params,
                  max_iterations=None, progress=None):
    """Run CW, GA, MGA or TS. Returns the raw result dict (not yet validated)."""
    if name == "CW":
        t0 = time.perf_counter()
        routes = cw.clarke_wright(instance, dist)
        elapsed = time.perf_counter() - t0
        cost = utils.solution_cost(routes, dist)
        return {"routes": routes, "cost": cost, "time": elapsed, "iterations": 0,
                "history": [(elapsed, cost)], "config": {}}
    if name in ("GA", "MGA"):
        return ga.genetic_algorithm(instance, dist, seed, budget, initial_routes=start_routes,
                                    memetic=(name == "MGA"), max_generations=max_iterations,
                                    progress=progress, **params["GA"])
    if name == "TS":
        return ts.tabu_search(instance, dist, seed, budget, start_routes,
                              max_iterations=max_iterations, progress=progress, **params["TS"])
    raise ValueError(f"unknown algorithm {name}")


def validate(result, instance):
    """Independent check. Returns (feasible, message)."""
    if result.get("routes") is None or not math.isfinite(result.get("cost", math.inf)):
        return False, "no feasible solution found"
    return utils.check_solution(result["routes"], instance, result["cost"])


# ---------------------------------------------------------------- resumable storage

def csv_path(experiment):
    return os.path.join(RESULTS_DIR, f"runs_{experiment}.csv")


def done_keys(experiment):
    path = csv_path(experiment)
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                keys.add((row["instance"], row["algorithm"], row["variant"], row["seed"]))
    return keys


def store(experiment, row, solution):
    path = csv_path(experiment)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    with open(os.path.join(RESULTS_DIR, f"solutions_{experiment}.jsonl"), "a") as f:
        f.write(json.dumps(solution) + "\n")


def execute(experiment, instance_name, algorithm, seed, budget, variant="default",
            params=None, keys=None):
    """Run one configuration if it is not done yet, validate it and store it."""
    keys = done_keys(experiment) if keys is None else keys
    if (instance_name, algorithm, variant, str(seed)) in keys:
        return None
    params = params or tuned_params()
    instance = inst.load_instance(instance_name)
    dist = utils.distance_matrix(instance)
    start_routes, how = (None, "") if algorithm == "CW" else cw.initial_solution(instance, dist)
    result = run_algorithm(algorithm, instance, dist, seed, budget, start_routes, params)
    feasible, message = validate(result, instance)
    reference, reference_type = reference_value(instance_name)
    cost = result["cost"] if result.get("routes") is not None else math.inf
    gap = (100 * (cost - reference) / reference) if (feasible and reference) else ""
    row = {
        "experiment": experiment, "instance": instance_name, "algorithm": algorithm,
        "variant": variant, "seed": seed, "budget_s": round(budget, 3) if budget else "",
        "feasible": int(feasible), "check": message,
        "cost": round(cost, 6) if math.isfinite(cost) else "inf",
        "reference": reference if reference is not None else "", "reference_type": reference_type,
        "gap_pct": round(gap, 4) + 0.0 if gap != "" else "",     # + 0.0 turns -0.0 into 0.0
        "num_routes": len(result["routes"]) if result.get("routes") else "",
        "K": instance["K"], "time_s": round(result["time"], 4),
        "iterations": result.get("iterations", 0), "start": how,
        "config": json.dumps(result.get("config", {})),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    solution = {
        "experiment": experiment, "instance": instance_name, "algorithm": algorithm,
        "variant": variant, "seed": seed, "feasible": feasible, "cost": row["cost"],
        "routes": result.get("routes"), "history": result.get("history", []),
        "diversity_history": result.get("diversity_history", []),
    }
    store(experiment, row, solution)
    print(f"[{experiment}] {instance_name:10s} {algorithm:3s} {variant:14s} seed={seed} "
          f"cost={row['cost']} gap={row['gap_pct']} feasible={feasible} t={row['time_s']}s",
          flush=True)
    return row


# ---------------------------------------------------------------- hardware

def save_hardware_info():
    def sh(command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return "unknown"
    import importlib.metadata as md
    versions = {}
    for package in ["matplotlib", "scipy", "streamlit", "plotly", "pandas"]:
        try:
            versions[package] = md.version(package)
        except Exception:
            versions[package] = "not installed"
    info = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": platform.machine(),
        "os": platform.platform(),
        "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]) if sys.platform == "darwin" else platform.processor(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": sh(["sysctl", "-n", "hw.memsize"]) if sys.platform == "darwin" else "unknown",
        "python": sys.version.split()[0],
        "packages": versions,
        "power": sh(["pmset", "-g", "batt"]).replace("\n", " | ") if sys.platform == "darwin" else "unknown",
    }
    with open(os.path.join(RESULTS_DIR, "hardware.json"), "a") as f:
        f.write(json.dumps(info) + "\n")
    with open(os.path.join(RESULTS_DIR, "hardware.txt"), "a") as f:
        for key, value in info.items():
            f.write(f"{key}: {value}\n")
        f.write("\n")
    return info


# ---------------------------------------------------------------- experiments

def experiment_tune():
    """Tabu tenure study + small GA tuning, A-n32-k5 only, tuning seeds, 15 s."""
    budget = 15 * BUDGET_SCALE
    base = tuned_params() if os.path.exists(os.path.join(RESULTS_DIR, "tuned_params.json")) else \
        {"GA": dict(DEFAULT_GA), "TS": dict(DEFAULT_TS)}
    keys = done_keys("tune")
    for tenure in [5, 10, 20, 30, 40]:
        params = copy.deepcopy(base)
        params["TS"]["tenure"] = tenure
        for seed in TUNING_SEEDS:
            execute("tune", "A-n32-k5", "TS", seed, budget, f"tenure={tenure}", params, keys)
    for rate in [0.2, 0.5]:
        for sweep in [0.0, 0.5]:
            params = copy.deepcopy(base)
            params["GA"].update(mutation_rate=rate, init_sweep_fraction=sweep)
            for seed in TUNING_SEEDS:
                execute("tune", "A-n32-k5", "GA", seed, budget, f"pm={rate},sweep={sweep}", params, keys)
    choose_tuned_params()


def choose_tuned_params():
    """Pick the variant with the lowest mean cost (ties: first listed) and freeze it."""
    rows = read_rows("tune")
    def best_variant(algorithm):
        groups = {}
        for row in rows:
            if row["algorithm"] == algorithm and row["feasible"] == "1":
                groups.setdefault(row["variant"], []).append(float(row["cost"]))
        return min(groups, key=lambda v: sum(groups[v]) / len(groups[v])) if groups else None
    chosen = {"GA": dict(DEFAULT_GA), "TS": dict(DEFAULT_TS)}
    ts_variant, ga_variant = best_variant("TS"), best_variant("GA")
    if ts_variant:
        chosen["TS"]["tenure"] = int(ts_variant.split("=")[1])
    if ga_variant:
        rate, sweep = [float(p.split("=")[1]) for p in ga_variant.split(",")]
        chosen["GA"].update(mutation_rate=rate, init_sweep_fraction=sweep)
    chosen["chosen_by"] = "lowest mean cost on A-n32-k5, tuning seeds 90001-90005, 15 s"
    with open(os.path.join(RESULTS_DIR, "tuned_params.json"), "w") as f:
        json.dump(chosen, f, indent=1)
    print("tuned parameters:", chosen)
    return chosen


def experiment_tiny():
    """Exact optimum by DP, then CW once and GA/MGA/TS x 10 seeds with 2 s each."""
    exact_path = os.path.join(RESULTS_DIR, "tiny_exact.csv")
    if not os.path.exists(exact_path):
        rows = []
        for name in TINY_INSTANCES:
            instance = inst.load_instance(name)
            dist = utils.distance_matrix(instance)
            t0 = time.perf_counter()
            optimum, routes = ex.solve_exact(instance, dist)
            elapsed = time.perf_counter() - t0
            ok, message = utils.check_solution(routes, instance, optimum)
            if not ok:
                raise RuntimeError(f"exact solution of {name} failed the check: {message}")
            rows.append({"instance": name, "n": len(instance["coords"]) - 1,
                         "sum_demand": sum(instance["demands"]), "capacity": instance["capacity"],
                         "K": instance["K"], "optimum": round(optimum, 6),
                         "num_routes": len(routes), "routes": json.dumps(routes),
                         "time_s": round(elapsed, 4), "check": message})
        with open(exact_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("exact optima:", [(r["instance"], r["optimum"]) for r in rows])
    keys = done_keys("tiny")
    budget = max(0.2, 2 * BUDGET_SCALE)
    for name in TINY_INSTANCES:
        execute("tiny", name, "CW", "-", 0, keys=keys)
        for algorithm in METAHEURISTICS:
            for seed in SEEDS:
                execute("tiny", name, algorithm, seed, budget, keys=keys)


def experiment_main(instances=None):
    keys = done_keys("main")
    for name in instances or MAIN_INSTANCES:
        n = len(inst.load_instance(name)["coords"]) - 1
        execute("main", name, "CW", "-", 0, keys=keys)
        for seed in SEEDS:                      # interleave algorithms per seed
            for algorithm in METAHEURISTICS:
                execute("main", name, algorithm, seed, time_budget(n), keys=keys)


def reuse_main_runs(experiment, instance_name, algorithm, variant, keys):
    """Copy finished `main` runs into another experiment instead of running them again.
    Only valid when the configuration is identical (same instance, algorithm, parameters,
    seeds and budget); the copied rows keep their original timestamp and get
    variant=`variant` and check='<check> [reused from main]'."""
    main_rows = {(r["seed"]): r for r in read_rows("main")
                 if r["instance"] == instance_name and r["algorithm"] == algorithm}
    solutions = {}
    path = os.path.join(RESULTS_DIR, "solutions_main.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                s = json.loads(line)
                if s["instance"] == instance_name and s["algorithm"] == algorithm:
                    solutions[str(s["seed"])] = s
    for seed in SEEDS:
        key = (instance_name, algorithm, variant, str(seed))
        row = main_rows.get(str(seed))
        if key in keys or row is None or str(seed) not in solutions:
            continue
        if float(row["budget_s"]) != round(time_budget(len(inst.load_instance(instance_name)["coords"]) - 1), 3):
            continue                                    # different budget: not compatible
        row = dict(row, experiment=experiment, variant=variant, check=row["check"] + " [reused from main]")
        solution = dict(solutions[str(seed)], experiment=experiment, variant=variant)
        store(experiment, row, solution)
        keys.add(key)
        print(f"[{experiment}] {instance_name} {algorithm} {variant} seed={seed} reused from main "
              f"(cost={row['cost']})", flush=True)


def experiment_mutation():
    """Sensitivity: plain GA with swap / inversion / insertion on A-n45-k6, same budget
    as the main experiment. The swap runs ARE the main GA runs (the tuned GA uses swap),
    so they are copied from `main` instead of being run twice."""
    keys = done_keys("mutation")
    base = tuned_params()
    if base["GA"]["mutation"] == "swap":
        reuse_main_runs("mutation", "A-n45-k6", "GA", "swap", keys)
    for seed in SEEDS:
        for operator in ["swap", "inversion", "insertion"]:
            params = copy.deepcopy(base)
            params["GA"]["mutation"] = operator
            execute("mutation", "A-n45-k6", "GA", seed, time_budget(44), operator, params, keys)


def experiment_bosphorus():
    """Same MediDrone instance with P = 0; the P = 150 runs come from `main`."""
    keys = done_keys("bosphorus")
    execute("bosphorus", "medidrone-p0", "CW", "-", 0, keys=keys)
    for seed in SEEDS:
        for algorithm in METAHEURISTICS:
            execute("bosphorus", "medidrone-p0", algorithm, seed, time_budget(100), keys=keys)


def _median_time(function, repeats=3):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        function()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def experiment_complexity():
    """Task 6: time per GA/MGA generation, TS iteration, Split decode, and
    delta vs full re-evaluation per move, for n in COMPLEXITY_SIZES."""
    path = os.path.join(RESULTS_DIR, "complexity.csv")
    rows = []
    params = tuned_params()
    for n in COMPLEXITY_SIZES:
        instance = inst.generate_instance(f"cx-n{n}", n, inst.TEAM_SEED, 100, clustered=False)
        dist = utils.distance_matrix(instance)
        rng = random.Random(1)
        K = instance["K"]
        lam = max(max(row) for row in dist) / 10
        tours = []
        for _ in range(20):
            tour = list(range(1, n + 1))
            rng.shuffle(tour)
            tours.append(tour)
        sweep = [ga.sweep_tour(instance, rng) for _ in range(20)]
        record = lambda metric, seconds, extra="": rows.append(
            {"n": n, "K": K, "metric": metric, "seconds": seconds, "extra": extra})

        record("split_classic", _median_time(lambda: [ga.split_classic(t, instance, dist) for t in sweep]) / 20)
        record("split_bounded_strict", _median_time(lambda: [ga.split(t, instance, dist) for t in sweep]) / 20)
        record("split_bounded_penalty", _median_time(lambda: [ga.split(t, instance, dist, lam) for t in tours]) / 20)

        start, how = cw.initial_solution(instance, dist)
        for name, memetic in [("ga_generation", False), ("mga_generation", True)]:
            g = params["GA"]
            def run(gens):
                return ga.genetic_algorithm(instance, dist, 1, None, initial_routes=start,
                                            memetic=memetic, max_generations=gens, **g)["time"]
            t1 = min(run(1) for _ in range(2))
            t6 = min(run(6) for _ in range(2))
            record(name, max(t6 - t1, 1e-9) / 5)

        iterations = 20 if n <= 100 else 8
        def run_ts():
            return ts.tabu_search(instance, dist, 1, None, start, max_iterations=iterations,
                                  stagnation_limit=0, **params["TS"])["time"]
        record("ts_iteration", min(run_ts() for _ in range(2)) / iterations,
               f"moves={sum(1 for _ in ts.generate_moves(start))}")

        # delta evaluation vs full re-evaluation, per move, on the CW start solution
        moves = list(ts.generate_moves(start))
        sample = [moves[rng.randrange(len(moves))] for _ in range(2000)]
        loads = [utils.route_load(r, instance["demands"]) for r in start]
        q, Q = instance["demands"], instance["capacity"]
        def deltas():
            for m in sample:
                ts.distance_delta(start, m, dist) + lam * ts.overload_delta(loads, m, start, q, Q)
        def full():
            base = ts.penalized_cost(start, instance, dist, lam)
            for m in sample:
                new = copy.deepcopy(start)
                ts.apply_move(new, m)
                ts.penalized_cost(new, instance, dist, lam) - base
        record("delta_per_move", _median_time(deltas) / len(sample))
        record("full_per_move", _median_time(full) / len(sample))
        record("neighbourhood_size", len(moves))
        print(f"[complexity] n={n} done", flush=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["n", "K", "metric", "seconds", "extra"])
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- helpers

def read_rows(experiment):
    path = csv_path(experiment)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def solve_once(instance_name, algorithm, seed=1, budget=10.0):
    """`python main.py solve ...`: one validated run, printed (not stored)."""
    instance = inst.load_instance(instance_name)
    dist = utils.distance_matrix(instance)
    start, how = (None, "") if algorithm == "CW" else cw.initial_solution(instance, dist)
    result = run_algorithm(algorithm, instance, dist, seed, budget, start, tuned_params())
    feasible, message = validate(result, instance)
    reference, kind = reference_value(instance_name)
    print(f"{instance_name} {algorithm} seed={seed} budget={budget}s start={how or '-'}")
    print(f"  cost={result['cost']}  routes={len(result['routes']) if result.get('routes') else 0}"
          f"/{instance['K']}  time={result['time']:.2f}s  iterations={result.get('iterations', 0)}")
    print(f"  independent check: {'FEASIBLE' if feasible else 'NOT FEASIBLE'} ({message})")
    if feasible and reference:
        print(f"  gap to {kind} {reference}: {100 * (result['cost'] - reference) / reference:.2f}%")
    if result.get("routes"):
        for k, r in enumerate(result["routes"]):
            print(f"  route {k + 1}: 0 -> {' -> '.join(map(str, r))} -> 0  "
                  f"(load {utils.route_load(r, instance['demands'])}/{instance['capacity']})")
    return result
