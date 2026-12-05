"""
analysis.py - turns the raw CSV/JSONL results into summary tables, statistical
tests, complexity slopes and the report figures (matplotlib).

    python main.py report      (reads results/, writes results/*.csv, results/tables.md,
                                results/figures/*.png, results/best_solutions.json)
"""

import csv
import json
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import experiments
import instance as inst
import utils

ALG_COLORS = {"CW": "#8E8E93", "GA": "#3B82F6", "MGA": "#A855F7", "TS": "#10B981"}
OPERATOR_COLORS = {"swap": "#3B82F6", "inversion": "#F59E0B", "insertion": "#10B981"}


def results_dir():
    return experiments.RESULTS_DIR


def figures_dir():
    path = os.path.join(results_dir(), "figures")
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------- loading

def load_runs(experiment):
    rows = experiments.read_rows(experiment)
    for row in rows:
        row["feasible"] = row["feasible"] == "1"
        row["cost"] = float(row["cost"]) if row["cost"] not in ("", "inf") else math.inf
        row["time_s"] = float(row["time_s"])
        row["iterations"] = int(row["iterations"] or 0)
        row["gap_pct"] = float(row["gap_pct"]) + 0.0 if row["gap_pct"] != "" else None
        row["reference"] = float(row["reference"]) if row["reference"] != "" else None
    return rows


def load_solutions(experiment):
    path = os.path.join(results_dir(), f"solutions_{experiment}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(name, rows):
    if not rows:
        return
    path = os.path.join(results_dir(), name)
    fields = list(dict.fromkeys(k for row in rows for k in row))    # union of keys, first-seen order
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- summaries

def summarize(experiment):
    rows = load_runs(experiment)
    groups = {}
    for row in rows:
        groups.setdefault((row["instance"], row["algorithm"], row["variant"]), []).append(row)
    summary = []
    for (name, algorithm, variant), group in groups.items():
        costs = [r["cost"] for r in group if r["feasible"]]
        reference = group[0]["reference"]
        best_row = min((r for r in group if r["feasible"]), key=lambda r: r["cost"], default=None)
        entry = {
            "instance": name, "algorithm": algorithm, "variant": variant,
            "runs": len(group), "feasible_runs": len(costs),
            "feasibility_rate": round(len(costs) / len(group), 3),
            "best": round(min(costs), 3) if costs else "",
            "mean": round(statistics.mean(costs), 3) if costs else "",
            "median": round(statistics.median(costs), 3) if costs else "",
            "std": round(statistics.stdev(costs), 3) if len(costs) > 1 else 0.0,
            "worst": round(max(costs), 3) if costs else "",
            "reference": reference if reference is not None else "",
            "reference_type": group[0]["reference_type"],
            "best_gap_pct": round(100 * (min(costs) - reference) / reference, 3) + 0.0 if costs and reference else "",
            "mean_gap_pct": round(100 * (statistics.mean(costs) - reference) / reference, 3) + 0.0 if costs and reference else "",
            "mean_time_s": round(statistics.mean(r["time_s"] for r in group), 3),
            "mean_iterations": round(statistics.mean(r["iterations"] for r in group), 1),
            "routes_of_best": best_row["num_routes"] if best_row else "",
            "K": group[0]["K"],
        }
        if reference is not None and entry["reference_type"] == "exact optimum":
            entry["optimum_hits"] = sum(1 for c in costs if abs(c - reference) < 1e-6)
        if reference is not None and entry["reference_type"] == "BKS":
            # runs that reach the best-known value (a proven optimum for A-n32-k5 and A-n45-k6)
            entry["bks_hits"] = sum(1 for c in costs if c <= reference + 1e-6)
        summary.append(entry)
    order = {a: k for k, a in enumerate(["CW", "GA", "MGA", "TS"])}
    summary.sort(key=lambda e: (e["instance"], order.get(e["algorithm"], 9), e["variant"]))
    write_csv(f"summary_{experiment}.csv", summary)
    return summary


def best_solutions():
    """Best feasible solution per experiment / instance / algorithm (for figures and the app)."""
    best = {}
    for experiment in ["main", "tiny", "bosphorus", "mutation", "tune"]:
        for s in load_solutions(experiment):
            if not s["feasible"]:
                continue
            key = s["algorithm"] if s["variant"] == "default" else f"{s['algorithm']}:{s['variant']}"
            slot = best.setdefault(experiment, {}).setdefault(s["instance"], {})
            if key not in slot or float(s["cost"]) < slot[key]["cost"]:
                slot[key] = {"cost": float(s["cost"]), "routes": s["routes"], "seed": s["seed"],
                             "history": s["history"]}
    with open(os.path.join(results_dir(), "best_solutions.json"), "w") as f:
        json.dump(best, f)
    return best


# ---------------------------------------------------------------- statistics

def cliffs_delta(a, b):
    """Cliff's delta = P(a > b) - P(a < b) over all pairs (Cliff 1993).
    Negative = a tends to be LOWER (better, since we minimize cost)."""
    less = sum(1 for x in a for y in b if x < y)
    greater = sum(1 for x in a for y in b if x > y)
    return (greater - less) / (len(a) * len(b))


def magnitude(delta):
    d = abs(delta)                     # thresholds of Romano et al. (2006)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def statistical_tests(alpha=0.05):
    """Two-sided Mann-Whitney U per instance for GA vs TS, MGA vs TS, GA vs MGA,
    Holm correction over the whole family of tests."""
    from scipy.stats import mannwhitneyu
    rows = load_runs("main")
    costs = {}
    for row in rows:
        if row["algorithm"] in ("GA", "MGA", "TS") and row["feasible"]:
            costs.setdefault((row["instance"], row["algorithm"]), []).append(row["cost"])
    tests = []
    for name in experiments.MAIN_INSTANCES:
        for a, b in [("GA", "TS"), ("MGA", "TS"), ("GA", "MGA")]:
            x, y = costs.get((name, a), []), costs.get((name, b), [])
            if len(x) < 2 or len(y) < 2:
                continue
            if len(set(x + y)) == 1:
                u, p = len(x) * len(y) / 2, 1.0
            else:
                # independent (unpaired) samples: the same seed number does not pair a GA run
                # with a TS run, so the signed-rank test does not apply (see report 6.1)
                result = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
                u, p = float(result.statistic), float(result.pvalue)
            delta = cliffs_delta(x, y)
            tests.append({"instance": name, "comparison": f"{a} vs {b}",
                          "test": "Mann-Whitney U = Wilcoxon rank-sum, two-sided, normal approx. with tie correction",
                          "n_a": len(x), "n_b": len(y),
                          "median_a": round(statistics.median(x), 3),
                          "median_b": round(statistics.median(y), 3),
                          "U": u, "p_value": p, "cliffs_delta": round(delta, 3),
                          "effect": magnitude(delta)})
    # Holm-Bonferroni step-down correction
    order = sorted(range(len(tests)), key=lambda k: tests[k]["p_value"])
    m = len(tests)
    running = 0.0
    for rank, k in enumerate(order):
        adjusted = min(1.0, (m - rank) * tests[k]["p_value"])
        running = max(running, adjusted)
        tests[k]["p_holm"] = running
    for t in tests:
        t["significant_holm"] = t["p_holm"] < alpha
        better = t["comparison"].split(" vs ")[0] if t["cliffs_delta"] < 0 else t["comparison"].split(" vs ")[1]
        if not t["significant_holm"]:
            t["interpretation"] = "no significant difference after Holm correction"
        else:
            t["interpretation"] = f"{better} gives lower costs ({t['effect']} effect)"
        t["p_value"] = float(f"{t['p_value']:.3g}")
        t["p_holm"] = float(f"{t['p_holm']:.3g}")
    write_csv("stats.csv", tests)
    return tests


# ---------------------------------------------------------------- complexity

def fit_slope(xs, ys):
    """Least-squares slope of log(y) against log(x)."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    cov = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    var = sum((a - mx) ** 2 for a in lx)
    return cov / var


PREDICTED = {"ts_iteration": 2.0, "ga_generation": 2.0, "mga_generation": 2.0,
             "split_classic": 1.0, "split_bounded_strict": 2.0, "split_bounded_penalty": 2.0,
             "delta_per_move": 0.0, "full_per_move": 1.0, "neighbourhood_size": 2.0}


def complexity_slopes():
    path = os.path.join(results_dir(), "complexity.csv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    by_metric = {}
    for row in rows:
        by_metric.setdefault(row["metric"], []).append((int(row["n"]), float(row["seconds"]), int(row["K"])))
    slopes = []
    for metric, points in by_metric.items():
        points.sort()
        slope = fit_slope([p[0] for p in points], [p[1] for p in points])
        slopes.append({"metric": metric, "sizes": " ".join(str(p[0]) for p in points),
                       "values": " ".join(f"{p[1]:.3g}" for p in points),
                       "empirical_slope": round(slope, 3), "predicted_slope": PREDICTED.get(metric, "")})
    sizes = sorted({p[0] for p in by_metric.get("delta_per_move", [])})
    for n in sizes:
        d = dict((p[0], p[1]) for p in by_metric["delta_per_move"])[n]
        f_ = dict((p[0], p[1]) for p in by_metric["full_per_move"])[n]
        slopes.append({"metric": f"speedup_full_over_delta_n{n}", "sizes": str(n),
                       "values": f"{f_ / d:.1f}", "empirical_slope": "", "predicted_slope": ""})
    write_csv("complexity_slopes.csv", slopes)
    return slopes


# ---------------------------------------------------------------- figures

def style(ax, title=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25)
    if title:
        ax.set_title(title, fontsize=11)


def plot_routes(ax, instance, routes, title):
    coords = instance["coords"]
    cmap = plt.get_cmap("tab20")
    for k, r in enumerate(routes):
        path = [0] + r + [0]
        ax.plot([coords[c][0] for c in path], [coords[c][1] for c in path], "-",
                color=cmap(k % 20), lw=1.4, alpha=0.9)
        for a, b in zip(path, path[1:]):
            if utils.crosses(instance, a, b) and instance.get("penalty", 0) >= 0 and not instance["rounded"]:
                ax.plot([coords[a][0], coords[b][0]], [coords[a][1], coords[b][1]], ":",
                        color="black", lw=0.8)
    xs = [c[0] for c in coords[1:]]
    ys = [c[1] for c in coords[1:]]
    ax.scatter(xs, ys, s=12, color="#333333", zorder=3)
    ax.scatter([coords[0][0]], [coords[0][1]], s=120, marker="s", color="#EF4444", zorder=4, label="depot")
    if not instance["rounded"]:
        ax.axvline(500, color="#3B82F6", ls="--", lw=1.2)
        ax.text(250, 1010, "Europe (x < 500)", ha="center", fontsize=8)
        ax.text(750, 1010, "Asia (x >= 500)", ha="center", fontsize=8)
        ax.set_xlim(-20, 1020)
        ax.set_ylim(-20, 1040)
    ax.set_aspect("equal")
    style(ax, title)


def figure_instance():
    instance = inst.load_instance("medidrone")
    coords = instance["coords"]
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    for side, color in [("EU", "#3B82F6"), ("AS", "#10B981")]:
        pts = [(c, q) for c, q in zip(coords[1:], instance["demands"][1:]) if utils.side(c[0]) == side]
        ax.scatter([p[0][0] for p in pts], [p[0][1] for p in pts], s=[6 + 3 * p[1] for p in pts],
                   color=color, alpha=0.75, label=f"{'European' if side == 'EU' else 'Asian'} clinics ({len(pts)})")
    ax.scatter([500], [500], s=150, marker="s", color="#EF4444", label="central lab (depot)")
    ax.axvline(500, color="#64748B", ls="--", lw=1.2)
    ax.set_xlim(-20, 1020)
    ax.set_ylim(-20, 1020)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)
    style(ax, f"MediDrone instance (seed {instance['seed']}): n=100, "
              f"sum q={sum(instance['demands'])}, Q={instance['capacity']}, K={instance['K']}")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir(), "fig_medidrone_instance.png"), dpi=200)
    plt.close(fig)


def step_curve(history, grid):
    """Best cost at each grid time (None before the first feasible solution)."""
    values, k, current = [], 0, None
    for t in grid:
        while k < len(history) and history[k][0] <= t:
            current = history[k][1]
            k += 1
        values.append(current)
    return values


def figure_convergence(instance_name="A-n45-k6"):
    solutions = [s for s in load_solutions("main") if s["instance"] == instance_name and s["algorithm"] in ("GA", "MGA", "TS")]
    if not solutions:
        return
    runs = load_runs("main")
    budget = max(float(r["budget_s"] or 0) for r in runs if r["instance"] == instance_name)
    grid = [budget * k / 300 for k in range(301)]
    reference, _ = experiments.reference_value(instance_name)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for algorithm in ["GA", "MGA", "TS"]:
        curves = [step_curve(s["history"], grid) for s in solutions if s["algorithm"] == algorithm and s["history"]]
        for c in curves:
            ax.step(grid, [v if v is not None else float("nan") for v in c], where="post",
                    color=ALG_COLORS[algorithm], alpha=0.15, lw=0.8)
        median = []
        for k in range(len(grid)):
            vals = [c[k] for c in curves if c[k] is not None]
            median.append(statistics.median(vals) if len(vals) == len(curves) and vals else float("nan"))
        ax.step(grid, median, where="post", color=ALG_COLORS[algorithm], lw=2.2, label=f"{algorithm} (median of {len(curves)})")
    if reference:
        ax.axhline(reference, color="black", ls="--", lw=1, label=f"BKS {reference:g}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("best feasible cost")
    ax.legend(fontsize=8)
    style(ax, f"Convergence on {instance_name} (10 runs per algorithm)")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir(), f"fig_convergence_{instance_name}.png"), dpi=200)
    plt.close(fig)


def overall_best(best, experiment, instance_name):
    slot = best.get(experiment, {}).get(instance_name, {})
    candidates = [(v["cost"], k, v) for k, v in slot.items() if k in ("CW", "GA", "MGA", "TS")]
    return min(candidates, key=lambda c: c[0]) if candidates else None


def figure_routes(best):
    chosen = overall_best(best, "main", "medidrone")
    if not chosen:
        return
    cost, algorithm, entry = chosen
    instance = inst.load_instance("medidrone")
    fig, ax = plt.subplots(figsize=(7, 7))
    plot_routes(ax, instance, entry["routes"],
                f"Best MediDrone solution: {algorithm}, seed {entry['seed']}, cost {cost:.1f}\n"
                f"{len(entry['routes'])} drones, {utils.count_crossing_routes(entry['routes'], instance)} "
                f"routes cross the Bosphorus (dotted = crossing flight)")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir(), "fig_routes_medidrone.png"), dpi=200)
    plt.close(fig)


def bosphorus_table(best):
    """Compare the best P=0 and best P=150 solutions under common measures."""
    rows = []
    with_penalty = inst.load_instance("medidrone")
    for label, experiment, name in [("P = 0", "bosphorus", "medidrone-p0"), ("P = 150", "main", "medidrone")]:
        chosen = overall_best(best, experiment, name)
        if not chosen:
            continue
        cost, algorithm, entry = chosen
        routes = entry["routes"]
        loads = [utils.route_load(r, with_penalty["demands"]) for r in routes]
        euclid = utils.euclidean_length(routes, with_penalty)
        edges = utils.count_crossing_edges(routes, with_penalty)
        rows.append({
            "setting": label, "algorithm": algorithm, "seed": entry["seed"],
            "objective_in_own_setting": round(cost, 2),
            "euclidean_distance": round(euclid, 2),
            "objective_with_P150": round(euclid + 150 * edges, 2),
            "crossing_edges": edges,
            "crossing_routes": utils.count_crossing_routes(routes, with_penalty),
            "vehicles_used": len(routes), "K": with_penalty["K"],
            "mean_utilization": round(sum(loads) / (len(routes) * with_penalty["capacity"]), 3),
            "max_load": max(loads), "min_load": min(loads),
        })
    write_csv("bosphorus_comparison.csv", rows)
    return rows


def figure_bosphorus(best):
    pairs = [("bosphorus", "medidrone-p0", "P = 0"), ("main", "medidrone", "P = 150")]
    chosen = [(overall_best(best, e, n), t) for e, n, t in pairs]
    if any(c is None for c, _ in chosen):
        return
    instance = inst.load_instance("medidrone")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
    for ax, ((cost, algorithm, entry), title) in zip(axes, chosen):
        routes = entry["routes"]
        plot_routes(ax, instance, routes,
                    f"{title}: best {algorithm} solution\nEuclidean {utils.euclidean_length(routes, instance):.0f}, "
                    f"crossing flights {utils.count_crossing_edges(routes, instance)}, "
                    f"crossing routes {utils.count_crossing_routes(routes, instance)}")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir(), "fig_bosphorus_comparison.png"), dpi=200)
    plt.close(fig)


def figure_complexity():
    path = os.path.join(results_dir(), "complexity.csv")
    if not os.path.exists(path):
        return
    with open(path) as f:
        rows = list(csv.DictReader(f))
    series = {}
    for row in rows:
        series.setdefault(row["metric"], []).append((int(row["n"]), float(row["seconds"])))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    labels = {"ts_iteration": ("TS iteration", "#10B981"), "ga_generation": ("GA generation", "#3B82F6"),
              "mga_generation": ("MGA generation", "#A855F7"), "split_bounded_penalty": ("K-bounded Split (penalty)", "#F59E0B"),
              "split_bounded_strict": ("K-bounded Split (strict)", "#EAB308"), "split_classic": ("classic Split", "#64748B")}
    for metric, (label, color) in labels.items():
        if metric in series:
            pts = sorted(series[metric])
            slope = fit_slope([p[0] for p in pts], [p[1] for p in pts])
            axes[0].loglog([p[0] for p in pts], [p[1] for p in pts], "o-", color=color,
                           label=f"{label}: slope {slope:.2f}")
    axes[0].set_xlabel("number of customers n")
    axes[0].set_ylabel("seconds")
    axes[0].legend(fontsize=7)
    style(axes[0], "Time per iteration / decode (log-log)")
    for metric, label, color in [("delta_per_move", "O(1) delta", "#10B981"), ("full_per_move", "full re-evaluation", "#EF4444")]:
        if metric in series:
            pts = sorted(series[metric])
            slope = fit_slope([p[0] for p in pts], [p[1] for p in pts])
            axes[1].loglog([p[0] for p in pts], [p[1] for p in pts], "o-", color=color,
                           label=f"{label}: slope {slope:.2f}")
    axes[1].set_xlabel("number of customers n")
    axes[1].set_ylabel("seconds per evaluated move")
    axes[1].legend(fontsize=8)
    style(axes[1], "Delta evaluation vs full re-evaluation (log-log)")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir(), "fig_complexity_loglog.png"), dpi=200)
    plt.close(fig)


def figure_mutation():
    runs = [r for r in load_runs("mutation") if r["feasible"]]
    if not runs:
        return
    solutions = load_solutions("mutation")
    operators = ["swap", "inversion", "insertion"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    data = [[r["gap_pct"] for r in runs if r["variant"] == op] for op in operators]
    axes[0].boxplot(data, tick_labels=operators)
    for k, values in enumerate(data):
        axes[0].scatter([k + 1] * len(values), values, color=OPERATOR_COLORS[operators[k]], s=14, zorder=3)
    axes[0].set_ylabel("gap to BKS (%)")
    style(axes[0], "Final gap (A-n45-k6, plain GA, 10 seeds)")
    budget = max(float(r["budget_s"]) for r in runs)
    grid = [budget * k / 200 for k in range(201)]
    for op in operators:
        curves = [step_curve(s["history"], grid) for s in solutions if s["variant"] == op and s["history"]]
        median = []
        for k in range(len(grid)):
            vals = [c[k] for c in curves if c[k] is not None]
            median.append(statistics.median(vals) if vals and len(vals) == len(curves) else float("nan"))
        axes[1].step(grid, median, where="post", color=OPERATOR_COLORS[op], lw=2, label=op)
        div = [step_curve(s["diversity_history"], grid) for s in solutions if s["variant"] == op]
        mean_div = []
        for k in range(len(grid)):
            vals = [c[k] for c in div if c[k] is not None]
            mean_div.append(statistics.mean(vals) if vals else float("nan"))
        axes[2].plot(grid, mean_div, color=OPERATOR_COLORS[op], lw=2, label=op)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("median best feasible cost")
    axes[1].legend()
    style(axes[1], "Convergence (median over seeds)")
    axes[2].set_xlabel("time (s)")
    axes[2].set_ylabel("distinct fitness values / population")
    axes[2].set_ylim(0, 1.05)                  # full scale: avoids exaggerating small changes
    axes[2].legend()
    style(axes[2], "Population diversity (mean over seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir(), "fig_mutation_study.png"), dpi=200)
    plt.close(fig)


def figure_tuning():
    runs = [r for r in load_runs("tune") if r["algorithm"] == "TS"]
    if not runs:
        return
    tenures = sorted({int(r["variant"].split("=")[1]) for r in runs})
    data = [[r["gap_pct"] for r in runs if r["variant"] == f"tenure={t}" and r["feasible"]] for t in tenures]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.boxplot(data, tick_labels=[str(t) for t in tenures])
    means = [statistics.mean(d) if d else float("nan") for d in data]
    ax.plot(range(1, len(tenures) + 1), means, "o-", color="#10B981", label="mean")
    ax.set_xlabel("tabu tenure (iterations)")
    ax.set_ylabel("gap to BKS 784 (%)")
    ax.legend()
    style(ax, "Tabu tenure study (A-n32-k5, 5 tuning seeds, 15 s)")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir(), "fig_tenure_study.png"), dpi=200)
    plt.close(fig)


def figure_gaps():
    runs = [r for r in load_runs("main") if r["feasible"] and r["gap_pct"] is not None and r["algorithm"] != "CW"]
    if not runs:
        return
    names = [n for n in experiments.MAIN_INSTANCES if n.startswith("A-")]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    width = 0.25
    for k, algorithm in enumerate(["GA", "MGA", "TS"]):
        data = [[r["gap_pct"] for r in runs if r["instance"] == n and r["algorithm"] == algorithm] for n in names]
        positions = [i + (k - 1) * width for i in range(len(names))]
        bp = ax.boxplot(data, positions=positions, widths=width * 0.85, patch_artist=True)
        for box in bp["boxes"]:
            box.set_facecolor(ALG_COLORS[algorithm])
            box.set_alpha(0.6)
        ax.plot([], [], color=ALG_COLORS[algorithm], lw=6, alpha=0.6, label=algorithm)
    cw_rows = {r["instance"]: r for r in load_runs("main") if r["algorithm"] == "CW"}
    for i, n in enumerate(names):
        row = cw_rows.get(n)
        if not row or not row["reference"]:
            continue
        if row["feasible"]:
            gap = 100 * (row["cost"] - row["reference"]) / row["reference"]
            ax.plot([i - 0.4, i + 0.4], [gap, gap], color="#8E8E93", ls="--", lw=1)
        else:                      # e.g. A-n45-k6: CW uses more than K routes -> no valid gap
            ax.annotate("CW infeasible\n(> K routes)", xy=(i, 0), xytext=(i, -1.2), ha="center",
                        fontsize=7, color="#C0392B")
    ax.plot([], [], color="#8E8E93", ls="--", label="Clarke–Wright (feasible only)")
    ax.set_ylim(bottom=-2)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("gap to BKS (%)")
    ax.legend(fontsize=8)
    style(ax, "Gap distribution over 10 seeds (equal time budgets)")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir(), "fig_gap_boxplots.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- markdown tables

def markdown_table(rows, columns):
    if not rows:
        return "_no data_\n"
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def write_tables(summaries, tests, slopes, bosphorus):
    parts = ["# Result tables (generated by `python main.py report` - do not edit by hand)\n"]
    cols = ["instance", "algorithm", "runs", "feasible_runs", "best", "mean", "median", "std",
            "best_gap_pct", "mean_gap_pct", "bks_hits", "mean_time_s", "mean_iterations", "routes_of_best", "K"]
    parts.append("## Main experiment\n" + markdown_table(summaries.get("main", []), cols))
    parts.append("## Tiny instances (reference = exact optimum)\n" + markdown_table(
        summaries.get("tiny", []), ["instance", "algorithm", "runs", "feasible_runs", "optimum_hits",
                                    "best", "mean", "reference", "mean_time_s"]))
    parts.append("## Bosphorus (P = 0 runs)\n" + markdown_table(summaries.get("bosphorus", []), cols))
    parts.append("## Bosphorus comparison of best solutions\n" + markdown_table(
        bosphorus, list(bosphorus[0].keys()) if bosphorus else []))
    parts.append("## Mutation operator study (A-n45-k6)\n" + markdown_table(
        summaries.get("mutation", []), ["variant", "runs", "feasible_runs", "best", "mean", "median", "std",
                                        "mean_gap_pct", "mean_iterations"]))
    parts.append("## Tuning (A-n32-k5, tuning seeds)\n" + markdown_table(
        summaries.get("tune", []), ["algorithm", "variant", "runs", "best", "mean", "std", "mean_gap_pct"]))
    parts.append("## Statistical tests (Mann-Whitney U, two-sided, Holm-corrected)\n" + markdown_table(
        tests, ["instance", "comparison", "median_a", "median_b", "U", "p_value", "p_holm",
                "cliffs_delta", "effect", "interpretation"]))
    parts.append("## Complexity slopes\n" + markdown_table(
        slopes, ["metric", "sizes", "values", "empirical_slope", "predicted_slope"]))
    with open(os.path.join(results_dir(), "tables.md"), "w") as f:
        f.write("\n".join(parts))


def run_all():
    summaries = {}
    for experiment in ["tune", "tiny", "main", "mutation", "bosphorus"]:
        if experiments.read_rows(experiment):
            summaries[experiment] = summarize(experiment)
    best = best_solutions()
    tests = statistical_tests() if experiments.read_rows("main") else []
    slopes = complexity_slopes()
    bosphorus = bosphorus_table(best)
    figure_instance()
    figure_convergence("A-n45-k6")
    figure_convergence("medidrone")
    figure_routes(best)
    figure_bosphorus(best)
    figure_complexity()
    figure_mutation()
    figure_tuning()
    figure_gaps()
    write_tables(summaries, tests, slopes, bosphorus)
    print("report material written to", results_dir())
