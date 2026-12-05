"""
app.py - MediDrone Istanbul - Intelligent Route Optimization (Streamlit app).

    streamlit run app.py

Runs locally, offline, without API keys. It calls the REAL algorithm modules of
this project; saved results are read from results/ (produced by main.py).
Live runs on the "Live Optimization" page are demonstrations, not part of the
formal experiments, and are labelled as such.

"""

import json
import math
import os
import random
import statistics
import time

import pandas as pd
import streamlit as st

import app_charts as ch
import clarke_wright as cw
import experiments
import genetic_algorithm as ga
import instance as inst
import tabu_search as ts
import utils

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
PRODUCT = "MediDrone Istanbul — Intelligent Route Optimization"
ALGORITHMS = {"CW": "Clarke–Wright Savings", "GA": "Genetic Algorithm",
              "MGA": "Memetic Genetic Algorithm", "TS": "Tabu Search"}
DATASET_LABELS = {"medidrone": "MediDrone (team instance, P = 150)",
                  "medidrone-p0": "MediDrone without penalty (P = 0)",
                  "A-n32-k5": "A-n32-k5 (31 customers)", "A-n45-k6": "A-n45-k6 (44 customers)",
                  "A-n60-k9": "A-n60-k9 (59 customers)", "A-n80-k10": "A-n80-k10 (79 customers)",
                  "tiny-n7": "Tiny n = 7", "tiny-n8": "Tiny n = 8", "tiny-n9": "Tiny n = 9"}

st.set_page_config(page_title="MediDrone Istanbul", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.02em;}
.md-hero {font-size: 2.1rem; font-weight: 650; color: #F5F5F7; margin-bottom: 0.2rem;}
.md-sub {color: #8B8F98; font-size: 1.02rem; margin-bottom: 1.4rem;}
.md-card {background: #111318; border: 1px solid #1E2128; border-radius: 14px; padding: 16px 18px; height: 100%;}
.md-card .label {color: #8B8F98; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em;}
.md-card .value {color: #F5F5F7; font-size: 1.55rem; font-weight: 600; margin-top: 4px;}
.md-card .note {color: #8B8F98; font-size: 0.82rem; margin-top: 2px;}
.md-accent-blue {border-top: 2px solid #3B82F6;} .md-accent-green {border-top: 2px solid #10B981;}
.md-accent-amber {border-top: 2px solid #F59E0B;} .md-accent-purple {border-top: 2px solid #A855F7;}
.md-accent-gray {border-top: 2px solid #4B5563;}
.md-badge {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;}
.md-ok {background: rgba(16,185,129,0.12); color: #34D399; border: 1px solid rgba(16,185,129,0.4);}
.md-bad {background: rgba(239,68,68,0.12); color: #F87171; border: 1px solid rgba(239,68,68,0.4);}
.md-live {background: rgba(245,158,11,0.12); color: #FBBF24; border: 1px solid rgba(245,158,11,0.4);}
.md-saved {background: rgba(59,130,246,0.12); color: #60A5FA; border: 1px solid rgba(59,130,246,0.4);}
.md-section {color: #F5F5F7; font-size: 1.15rem; font-weight: 600; margin: 1.4rem 0 0.6rem 0;}
.md-muted {color: #8B8F98; font-size: 0.9rem;}
div[data-testid="stMetric"] {background: #111318; border: 1px solid #1E2128; border-radius: 12px; padding: 10px 14px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- data access (cached)

@st.cache_data(show_spinner=False)
def get_instance(name):
    return inst.load_instance(name)


@st.cache_data(show_spinner=False)
def get_dist(name):
    return utils.distance_matrix(inst.load_instance(name))


@st.cache_data(ttl=30, show_spinner=False)
def read_csv(filename):
    path = os.path.join(RESULTS, filename)
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def read_json(filename):
    path = os.path.join(RESULTS, filename)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data(ttl=30, show_spinner=False)
def read_jsonl(filename):
    path = os.path.join(RESULTS, filename)
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass                      # a half-written last line while experiments run
    return rows


def saved_tuned_params():
    params = {"GA": dict(experiments.DEFAULT_GA), "TS": dict(experiments.DEFAULT_TS)}
    saved = read_json("tuned_params.json")
    if saved:
        params["GA"].update(saved.get("GA", {}))
        params["TS"].update(saved.get("TS", {}))
    return params


def reference_for(name):
    """(value, label) used for gaps. MediDrone has no proven optimum."""
    bks = inst.read_bks()
    if name in bks:
        return bks[name], "BKS (CVRPLIB)"
    if name.startswith("tiny"):
        exact = read_csv("tiny_exact.csv")
        if exact is not None and name in set(exact["instance"]):
            return float(exact[exact["instance"] == name]["optimum"].iloc[0]), "exact optimum (DP)"
        return None, "exact optimum not computed yet"
    best = read_json("best_solutions.json") or {}
    experiment = "bosphorus" if name == "medidrone-p0" else "main"
    slot = best.get(experiment, {}).get(name, {})
    costs = [v["cost"] for k, v in slot.items() if k in ALGORITHMS]
    if costs:
        return min(costs), "best observed in our experiments (NOT a proven optimum)"
    return None, "no reference available"


def card(label, value, note="", accent="blue"):
    st.markdown(f'<div class="md-card md-accent-{accent}"><div class="label">{label}</div>'
                f'<div class="value">{value}</div><div class="note">{note}</div></div>',
                unsafe_allow_html=True)


def badge(text, kind):
    st.markdown(f'<span class="md-badge md-{kind}">{text}</span>', unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="md-section">{title}</div>', unsafe_allow_html=True)


def fmt(x, digits=1):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:,.{digits}f}"


def missing(what, command):
    st.info(f"{what} is not available yet. Generate it with `{command}` (the app keeps working without it).")


def dataset_select(label, key, default="medidrone", options=None):
    options = options or list(DATASET_LABELS)
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, format_func=lambda n: DATASET_LABELS.get(n, n), key=key)


def validated(routes, instance, cost):
    if routes is None:
        return False, "no feasible solution"
    return utils.check_solution(routes, instance, cost)


def validation_badge(ok, message):
    if ok:
        badge("Independently validated: FEASIBLE", "ok")
    else:
        badge(f"NOT FEASIBLE — {message}", "bad")


def step_on_grid(history, grid):
    values, k, current = [], 0, None
    for t in grid:
        while k < len(history) and history[k][0] <= t:
            current = history[k][1]
            k += 1
        values.append(current)
    return values


def median_curve(histories, budget, points=200):
    grid = [budget * k / points for k in range(points + 1)]
    curves = [step_on_grid(h, grid) for h in histories if h]
    out = []
    for k, t in enumerate(grid):
        vals = [c[k] for c in curves if c[k] is not None]
        if curves and len(vals) == len(curves):
            out.append((t, statistics.median(vals)))
    return out


# ---------------------------------------------------------------- running algorithms

def run_algorithm(name, algorithm, seed, budget, params, progress=None):
    instance = get_instance(name)
    dist = get_dist(name)
    start, how = (None, "") if algorithm == "CW" else cw.initial_solution(instance, dist)
    t0 = time.perf_counter()
    result = experiments.run_algorithm(algorithm, instance, dist, seed, budget, start, params,
                                       progress=progress)
    wall = time.perf_counter() - t0
    ok, message = experiments.validate(result, instance)
    return {"instance": name, "algorithm": algorithm, "seed": seed, "budget": budget,
            "routes": result.get("routes"), "cost": result.get("cost", math.inf),
            "feasible": ok, "check": message, "time": result.get("time", wall),
            "iterations": result.get("iterations", 0), "history": result.get("history", []),
            "start": how, "params": params}


def baseline(name):
    """Clarke-Wright result for the improvement metric (raw, may exceed K)."""
    instance, dist = get_instance(name), get_dist(name)
    routes = cw.clarke_wright(instance, dist)
    cost = utils.solution_cost(routes, dist)
    ok, message = utils.check_solution(routes, instance, cost)
    return {"routes": routes, "cost": cost, "feasible": ok, "check": message}


# ---------------------------------------------------------------- sidebar

def sidebar():
    with st.sidebar:
        st.markdown('<div style="font-weight:650;font-size:1.05rem;">MediDrone Istanbul</div>'
                    '<div class="md-muted">Intelligent Route Optimization</div>', unsafe_allow_html=True)
        st.toggle("Presentation mode (8 s runs, MediDrone)", key="presentation",
                  help="Short, fixed time budgets for the oral presentation.")
        section("Saved results")
        for label, filename in [("Main experiment", "runs_main.csv"), ("Tiny instances", "runs_tiny.csv"),
                                ("Bosphorus P = 0", "runs_bosphorus.csv"), ("Mutation study", "runs_mutation.csv"),
                                ("Tuning", "runs_tune.csv"), ("Complexity", "complexity.csv")]:
            df = read_csv(filename)
            count = "missing" if df is None else f"{len(df)} rows"
            st.markdown(f'<div class="md-muted">{label}: {count}</div>', unsafe_allow_html=True)
        st.markdown('<div class="md-muted" style="margin-top:1rem;">Coordinates are the synthetic '
                    '1000 × 1000 grid required by the assignment, not real Istanbul geography.</div>',
                    unsafe_allow_html=True)


# ---------------------------------------------------------------- page 1: overview

def page_overview():
    instance = get_instance("medidrone")
    coords, demands = instance["coords"], instance["demands"]
    st.markdown(f'<div class="md-hero">{PRODUCT}</div>', unsafe_allow_html=True)
    st.markdown('<div class="md-sub">A drone fleet carries blood samples, vaccines and urgent medication from one '
                'central laboratory to clinics on both sides of the Bosphorus. Every clinic must be served exactly '
                'once, no drone may exceed its payload, every drone returns to the lab, and the total flight '
                'distance (with a penalty for crossing the strait) must be as small as possible: the Capacitated '
                'Vehicle Routing Problem (CVRP), an NP-hard problem.</div>', unsafe_allow_html=True)

    eu = sum(1 for c in coords[1:] if utils.side(c[0]) == "EU")
    cols = st.columns(6)
    with cols[0]:
        card("Clinics", len(coords) - 1, f"{eu} European · {len(coords) - 1 - eu} Asian", "blue")
    with cols[1]:
        card("Total demand", sum(demands), "payload units", "green")
    with cols[2]:
        card("Fleet size K", instance["K"], "⌈Σq / Q⌉ + 1", "purple")
    with cols[3]:
        card("Drone capacity Q", instance["capacity"], "payload units", "amber")
    with cols[4]:
        card("Bosphorus penalty P", instance["penalty"], "added per crossing flight", "blue")
    with cols[5]:
        card("Instance seed", instance["seed"], "6976 + 1639 + 2846", "gray")

    left, right = st.columns([3, 2])
    with left:
        section("Team instance")
        st.plotly_chart(ch.instance_map(instance, height=560), width="stretch", key="ov_map")
    with right:
        section("Algorithms")
        info = [("CW", "Clarke–Wright Savings", "Deterministic greedy merging of routes by savings. O(n² log n).", "gray"),
                ("GA", "Genetic Algorithm", "Giant-tour chromosome, optimal Split DP decoding, OX crossover, elitism.", "blue"),
                ("MGA", "Memetic GA", "The same GA, plus bounded 2-opt inside each route of every child.", "purple"),
                ("TS", "Tabu Search", "Relocate, swap and 2-opt moves with O(1) delta evaluation and arc tabu list.", "green")]
        for code, name, text, accent in info:
            card(code, name, text, accent)
            st.write("")
    section("Experimental results overview")
    summary = read_csv("summary_main.csv")
    if summary is None:
        missing("The main experiment summary", "python main.py main && python main.py report")
    else:
        table = summary.pivot_table(index="instance", columns="algorithm", values="mean", aggfunc="first")
        gaps = summary.pivot_table(index="instance", columns="algorithm", values="mean_gap_pct", aggfunc="first")
        st.markdown('<div class="md-muted">Mean cost over 10 seeds (equal time budgets). '
                    'Gap to the best-known solution in % for the CVRPLIB instances.</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.dataframe(table.round(1), width="stretch")
        c2.dataframe(gaps.round(2), width="stretch")


# ---------------------------------------------------------------- page 2: live optimization

def parameter_inputs(algorithm, prefix):
    params = saved_tuned_params()
    if algorithm in ("GA", "MGA"):
        c1, c2, c3 = st.columns(3)
        params["GA"]["pop_size"] = c1.number_input("Population size", 4, 200, int(params["GA"]["pop_size"]), key=prefix + "pop")
        params["GA"]["mutation_rate"] = c2.slider("Mutation rate", 0.0, 1.0, float(params["GA"]["mutation_rate"]), 0.05, key=prefix + "pm")
        params["GA"]["crossover_rate"] = c3.slider("Crossover rate", 0.0, 1.0, float(params["GA"]["crossover_rate"]), 0.05, key=prefix + "pc")
        c4, c5 = st.columns(2)
        ops = ["swap", "inversion", "insertion"]
        params["GA"]["mutation"] = c4.selectbox("Mutation operator", ops, ops.index(params["GA"]["mutation"]), key=prefix + "op")
        params["GA"]["init_sweep_fraction"] = c5.slider("Sweep tours in initial population", 0.0, 1.0,
                                                        float(params["GA"]["init_sweep_fraction"]), 0.1, key=prefix + "sw")
    elif algorithm == "TS":
        params["TS"]["tenure"] = st.slider("Tabu tenure (iterations)", 1, 60, int(params["TS"]["tenure"]), key=prefix + "ten")
    else:
        st.markdown('<div class="md-muted">Clarke–Wright has no parameters (deterministic).</div>', unsafe_allow_html=True)
    return params


def page_live():
    st.markdown('<div class="md-hero">Live Optimization</div>', unsafe_allow_html=True)
    badge("LIVE DEMO RUN — not part of the formal experiments", "live")
    st.write("")
    presentation = st.session_state.get("presentation", False)

    c1, c2 = st.columns([3, 2])
    with c1:
        name = dataset_select("Dataset", "live_dataset")
    with c2:
        algorithm = st.selectbox("Algorithm", list(ALGORITHMS), index=3, format_func=lambda a: ALGORITHMS[a], key="live_alg")
    with st.form("live_form"):                      # nothing runs until the button is pressed
        c3, c4 = st.columns([1, 3])
        with c3:
            seed = st.number_input("Seed", 0, 10 ** 6, 11461, key="live_seed")
        with c4:
            budget = st.slider("Time budget (s)", 1, 60, 8 if presentation else 10, key="live_budget")
        with st.expander("Algorithm parameters (defaults = tuned values used in the experiments)"):
            params = parameter_inputs(algorithm, "live_")
        submitted = st.form_submit_button("Run optimization", type="primary")

    if submitted:
        instance = get_instance(name)
        reference, ref_label = reference_for(name)
        base = baseline(name)
        status = st.empty()
        metrics_box = st.empty()
        chart_box = st.empty()
        map_box = st.empty()
        state = {"last_map": -10.0, "n": 0}

        def on_progress(info):
            state["n"] += 1
            best = info["best_cost"]
            gap = (100 * (best - reference) / reference) if (reference and math.isfinite(best)) else None
            with metrics_box.container():
                m = st.columns(4)
                m[0].metric("Iteration / generation", info["iteration"])
                m[1].metric("Elapsed", f"{info['elapsed']:.1f} s / {budget} s")
                m[2].metric("Best feasible objective", fmt(best))
                m[3].metric("Gap", f"{gap:.2f}%" if gap is not None else "—")
            chart_box.plotly_chart(ch.convergence_chart({algorithm: info["history"]}, reference, ref_label, height=300),
                                   width="stretch", key=f"live_conv_{state['n']}")
            if info["best_routes"] and info["elapsed"] - state["last_map"] >= 1.5:
                state["last_map"] = info["elapsed"]
                map_box.plotly_chart(ch.routes_map(instance, info["best_routes"], show_arrows=False, height=480,
                                                   title="Best feasible routes so far"),
                                     width="stretch", key=f"live_map_{state['n']}")

        status.info(f"Running {ALGORITHMS[algorithm]} on {DATASET_LABELS.get(name, name)} for {budget} s …")
        try:
            result = run_algorithm(name, algorithm, int(seed), float(budget), params, progress=on_progress)
            result["baseline"] = base
            result["reference"], result["reference_label"] = reference, ref_label
            st.session_state["live"] = result
            st.session_state["explorer_source"] = "Last live run"
        except Exception as error:                      # never crash the presentation
            st.session_state["live"] = None
            status.error(f"The run failed: {error}")
        else:
            status.empty()
        metrics_box.empty()
        chart_box.empty()
        map_box.empty()

    result = st.session_state.get("live")
    if not result:
        st.markdown('<div class="md-muted">Choose a dataset and an algorithm, then press <b>Run optimization</b>. '
                    'Presentation mode uses 8-second runs.</div>', unsafe_allow_html=True)
        live_fallback()
        return
    show_live_result(result)
    live_fallback()


def show_live_result(result):
    instance = get_instance(result["instance"])
    section(f"Result — {ALGORITHMS[result['algorithm']]} on {DATASET_LABELS.get(result['instance'], result['instance'])} "
            f"(seed {result['seed']}, {result['budget']:.0f} s)")
    badge("LIVE RESULT", "live")
    st.write("")
    validation_badge(result["feasible"], result["check"])
    st.write("")
    reference, ref_label = result.get("reference"), result.get("reference_label", "")
    base = result.get("baseline")
    cost = result["cost"]
    gap = 100 * (cost - reference) / reference if (reference and result["feasible"]) else None
    cols = st.columns(5)
    cols[0].metric("Total cost", fmt(cost))
    cols[1].metric("Runtime", f"{result['time']:.2f} s")
    cols[2].metric("Drones used", f"{len(result['routes']) if result['routes'] else 0} / {instance['K']}")
    cols[3].metric("Gap", f"{gap:.2f}%" if gap is not None else "—", help=ref_label)
    if base and base["feasible"] and result["feasible"]:
        cols[4].metric("vs Clarke–Wright", f"{100 * (base['cost'] - cost) / base['cost']:.2f}% better",
                       help=f"CW cost {base['cost']:.1f}")
    elif base:
        cols[4].metric("vs Clarke–Wright", "CW infeasible", help=f"CW: {base['check']}")
    st.markdown(f'<div class="md-muted">Reference: {ref_label}. Start solution: {result["start"] or "—"}. '
                f'Iterations / generations: {result["iterations"]}.</div>', unsafe_allow_html=True)
    if result["routes"]:
        left, right = st.columns([3, 2])
        left.plotly_chart(ch.routes_map(instance, result["routes"], height=560, title="Final routes"),
                          width="stretch", key="live_final_map")
        with right:
            right.plotly_chart(ch.convergence_chart({result["algorithm"]: result["history"]}, reference, ref_label, height=280),
                               width="stretch", key="live_final_conv")
            details = utils.route_details(result["routes"], instance)
            right.plotly_chart(ch.utilization_chart(details, height=260), width="stretch", key="live_final_util")
        st.dataframe(pd.DataFrame(details)[["route", "stops", "load", "remaining", "distance", "crossings", "customers"]],
                     width="stretch", hide_index=True)


def live_fallback():
    with st.expander("Backup: show a SAVED experiment result instead (if live execution is slow)"):
        best = read_json("best_solutions.json")
        if not best:
            missing("Saved best solutions", "python main.py report")
            return
        options = [(e, n, a) for e in ("main", "tiny", "bosphorus") for n, algs in best.get(e, {}).items()
                   for a in algs if a in ALGORITHMS]
        if not options:
            st.write("No saved solutions yet.")
            return
        choice = st.selectbox("Saved solution", options, key="fallback_choice",
                              format_func=lambda o: f"{DATASET_LABELS.get(o[1], o[1])} — {ALGORITHMS[o[2]]} ({o[0]})")
        e, n, a = choice
        entry = best[e][n][a]
        instance = get_instance(n)
        badge("SAVED RESULT from the formal experiments", "saved")
        ok, message = validated(entry["routes"], instance, entry["cost"])
        st.write("")
        validation_badge(ok, message)
        st.markdown(f'<div class="md-muted">Best of 10 seeds: cost {entry["cost"]:.2f} (seed {entry["seed"]}).</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(ch.routes_map(instance, entry["routes"], height=520), width="stretch", key="fallback_map")


# ---------------------------------------------------------------- page 3: route explorer

def page_explorer():
    st.markdown('<div class="md-hero">Route Explorer</div>', unsafe_allow_html=True)
    sources = ["Saved experiment best"]
    if st.session_state.get("live") and st.session_state["live"].get("routes"):
        sources.insert(0, "Last live run")
    default = st.session_state.get("explorer_source", sources[0])
    source = st.radio("Solution source", sources, index=sources.index(default) if default in sources else 0,
                      horizontal=True, key="explorer_source_radio")
    if source == "Last live run":
        live = st.session_state["live"]
        name, routes, cost = live["instance"], live["routes"], live["cost"]
        badge(f"LIVE RESULT — {ALGORITHMS[live['algorithm']]}, seed {live['seed']}", "live")
    else:
        best = read_json("best_solutions.json")
        if not best:
            missing("Saved solutions", "python main.py report")
            return
        c1, c2, c3 = st.columns(3)
        experiment = c1.selectbox("Experiment", [e for e in ("main", "bosphorus", "tiny") if e in best], key="ex_exp")
        names = list(best[experiment])
        name = c2.selectbox("Instance", names, format_func=lambda n: DATASET_LABELS.get(n, n), key="ex_inst")
        algs = [a for a in best[experiment][name] if a in ALGORITHMS]
        algorithm = c3.selectbox("Algorithm", algs, index=len(algs) - 1, format_func=lambda a: ALGORITHMS[a], key="ex_alg")
        entry = best[experiment][name][algorithm]
        routes, cost = entry["routes"], entry["cost"]
        badge(f"SAVED RESULT — best of 10 seeds (seed {entry['seed']})", "saved")
    instance = get_instance(name)
    ok, message = validated(routes, instance, cost)
    st.write("")
    validation_badge(ok, message)
    details = utils.route_details(routes, instance)
    labels = ["All drones"] + [f"Drone {d['route']}" for d in details]
    pick = st.selectbox("Highlight a drone", labels, key="ex_pick")
    selected = None if pick == "All drones" else labels.index(pick) - 1

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(ch.routes_map(instance, routes, selected=selected, height=640, show_labels=selected is not None,
                                      title=f"Cost {cost:,.1f} · {len(routes)} drones · "
                                            f"{utils.count_crossing_routes(routes, instance)} routes cross the strait"),
                        width="stretch", key="ex_map")
    with right:
        if selected is None:
            cols = st.columns(2)
            cols[0].metric("Total cost", fmt(cost))
            cols[1].metric("Drones", f"{len(routes)} / {instance['K']}")
            cols = st.columns(2)
            cols[0].metric("Crossing flights", utils.count_crossing_edges(routes, instance))
            cols[1].metric("Mean utilization", f"{100 * sum(d['utilization'] for d in details) / len(details):.0f}%")
        else:
            d = details[selected]
            st.markdown(f"**Drone {d['route']}** visits, in order:")
            st.code("Lab → " + " → ".join(map(str, d["customers"])) + " → Lab", language=None)
            cols = st.columns(2)
            cols[0].metric("Payload", f"{d['load']} / {d['capacity']}")
            cols[1].metric("Remaining capacity", d["remaining"])
            cols = st.columns(2)
            cols[0].metric("Route distance", fmt(d["distance"]))
            cols[1].metric("Bosphorus crossings", d["crossings"])
            st.progress(min(1.0, d["utilization"]), text=f"Capacity utilization {100 * d['utilization']:.0f}%")
            stops = [{"stop": k + 1, "clinic": c, "demand": instance["demands"][c],
                      "side": utils.side(instance["coords"][c][0]) if not instance["rounded"] else "—"}
                     for k, c in enumerate(d["customers"])]
            st.dataframe(pd.DataFrame(stops), hide_index=True, width="stretch", height=240)
        st.plotly_chart(ch.utilization_chart(details, height=280), width="stretch", key="ex_util")
    st.dataframe(pd.DataFrame(details)[["route", "stops", "load", "remaining", "utilization", "distance", "crossings"]]
                 .round(3), hide_index=True, width="stretch")


# ---------------------------------------------------------------- page 4: algorithm comparison

def page_compare():
    st.markdown('<div class="md-hero">Algorithm Comparison</div>', unsafe_allow_html=True)
    saved_tab, live_tab = st.tabs(["Saved experiment results", "Fresh live comparison"])
    with saved_tab:
        compare_saved()
    with live_tab:
        compare_live()


def compare_saved():
    badge("SAVED RESULTS — 10 seeds per algorithm, equal wall-clock budgets", "saved")
    sets = {"main": "Benchmarks + MediDrone", "tiny": "Tiny instances (exact optimum known)",
            "bosphorus": "MediDrone with P = 0"}
    available = [e for e in sets if read_csv(f"runs_{e}.csv") is not None]
    if not available:
        missing("Saved experiment runs", "python main.py all")
        return
    c1, c2 = st.columns(2)
    experiment = c1.selectbox("Experiment", available, format_func=lambda e: sets[e], key="cmp_exp")
    runs = read_csv(f"runs_{experiment}.csv")
    names = list(dict.fromkeys(runs["instance"]))
    name = c2.selectbox("Instance", names, format_func=lambda n: DATASET_LABELS.get(n, n), key="cmp_inst")
    df = runs[runs["instance"] == name]
    instance = get_instance(name)
    reference, ref_label = reference_for(name)

    summary = read_csv(f"summary_{experiment}.csv")
    if summary is not None:
        s = summary[summary["instance"] == name]
        cols = [c for c in ["algorithm", "runs", "feasible_runs", "feasibility_rate", "best", "mean", "median", "std",
                            "best_gap_pct", "mean_gap_pct", "optimum_hits", "bks_hits", "mean_time_s", "mean_iterations",
                            "routes_of_best", "K"] if c in s.columns]
        st.dataframe(s[cols], hide_index=True, width="stretch")
    st.markdown(f'<div class="md-muted">Reference: {ref_label}{f" = {reference:,.2f}" if reference else ""}. '
                f'Clarke–Wright is deterministic (one run); a CW row with feasible = 0 used more than K routes.</div>',
                unsafe_allow_html=True)

    feasible = df[df["feasible"] == 1]
    meta = feasible[feasible["algorithm"] != "CW"]
    c1, c2 = st.columns(2)
    values = {a: list(meta[meta["algorithm"] == a]["cost"]) for a in ["GA", "MGA", "TS"] if a in set(meta["algorithm"])}
    if values:
        c1.plotly_chart(ch.box_chart(values, "cost", title="Cost distribution over seeds"), width="stretch", key="cmp_box")
    rates = df.groupby("algorithm")["feasible"].mean().reindex(["CW", "GA", "MGA", "TS"]).dropna()
    times = df.groupby("algorithm")["time_s"].mean().reindex(["CW", "GA", "MGA", "TS"]).dropna()
    with c2:
        st.plotly_chart(ch.bar_chart(list(times.index), list(times.values), "mean runtime (s)",
                                     title="Runtime (equal budgets for GA / MGA / TS)", height=230), width="stretch", key="cmp_time")
        st.plotly_chart(ch.bar_chart(list(rates.index), list(100 * rates.values), "feasible runs (%)",
                                     title="Feasibility success rate", height=230, text_format="{:.0f}%"),
                        width="stretch", key="cmp_feas")
    solutions = [s for s in read_jsonl(f"solutions_{experiment}.jsonl") if s["instance"] == name]
    budget = float(df[df["algorithm"] != "CW"]["budget_s"].max()) if len(meta) else 0
    curves = {}
    for a in ["GA", "MGA", "TS"]:
        hist = [s["history"] for s in solutions if s["algorithm"] == a and s["feasible"]]
        if hist and budget:
            curves[f"{a} (median)"] = median_curve(hist, budget)
    if curves:
        st.plotly_chart(ch.convergence_chart(curves, reference, ref_label, title="Convergence: median best cost over seeds"),
                        width="stretch", key="cmp_conv")
    best = (read_json("best_solutions.json") or {}).get(experiment, {}).get(name, {})
    if best:
        section("Best route of each algorithm")
        algs = [a for a in ["CW", "GA", "MGA", "TS"] if a in best]
        for row_start in range(0, len(algs), 2):
            cols = st.columns(2)
            for col, a in zip(cols, algs[row_start:row_start + 2]):
                entry = best[a]
                ok, message = validated(entry["routes"], instance, entry["cost"])
                col.plotly_chart(ch.routes_map(instance, entry["routes"], show_arrows=False, height=420,
                                               title=f"{ALGORITHMS[a]} · {entry['cost']:,.1f} · "
                                                     f"{'feasible' if ok else 'NOT feasible'}"),
                                 width="stretch", key=f"cmp_route_{a}")
    if experiment == "tiny":
        tiny = read_csv("summary_tiny.csv")
        if tiny is not None and "optimum_hits" in tiny.columns:
            section("Exact-optimum success rate (out of 10 runs)")
            st.dataframe(tiny.pivot_table(index="instance", columns="algorithm", values="optimum_hits", aggfunc="first"),
                         width="stretch")


def compare_live():
    badge("LIVE COMPARISON — demonstration only, not part of the formal experiments", "live")
    presentation = st.session_state.get("presentation", False)
    with st.form("cmp_form"):
        c1, c2, c3 = st.columns([3, 1, 2])
        with c1:
            name = dataset_select("Dataset", "cmp_live_dataset")
        with c2:
            seed = st.number_input("Seed", 0, 10 ** 6, 11461, key="cmp_live_seed")
        with c3:
            budget = st.slider("Budget per metaheuristic (s)", 1, 30, 5 if presentation else 8, key="cmp_live_budget")
        go = st.form_submit_button("Run all four algorithms", type="primary")
    if go:
        params = saved_tuned_params()
        results = {}
        progress = st.progress(0.0, text="starting")
        for k, a in enumerate(["CW", "GA", "MGA", "TS"]):
            progress.progress(k / 4, text=f"running {ALGORITHMS[a]} …")
            results[a] = run_algorithm(name, a, int(seed), float(budget), params)
        progress.empty()
        st.session_state["compare_live"] = {"instance": name, "budget": budget, "seed": seed, "results": results}
    data = st.session_state.get("compare_live")
    if not data:
        st.markdown('<div class="md-muted">Runs CW once and GA, MGA and TS with the same time budget.</div>',
                    unsafe_allow_html=True)
        return
    instance = get_instance(data["instance"])
    reference, ref_label = reference_for(data["instance"])
    rows = []
    for a, r in data["results"].items():
        rows.append({"algorithm": ALGORITHMS[a], "cost": round(r["cost"], 2) if math.isfinite(r["cost"]) else None,
                     "feasible (independent check)": "yes" if r["feasible"] else f"no ({r['check']})",
                     "gap %": round(100 * (r["cost"] - reference) / reference, 2) if (reference and r["feasible"]) else None,
                     "time s": round(r["time"], 2), "drones": len(r["routes"]) if r["routes"] else 0,
                     "iterations": r["iterations"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.plotly_chart(ch.convergence_chart({a: r["history"] for a, r in data["results"].items() if a != "CW"},
                                         reference, ref_label, title="Live convergence"), width="stretch", key="cmp_live_conv")
    algs = list(data["results"])
    for row_start in range(0, 4, 2):
        cols = st.columns(2)
        for col, a in zip(cols, algs[row_start:row_start + 2]):
            r = data["results"][a]
            if r["routes"]:
                col.plotly_chart(ch.routes_map(instance, r["routes"], show_arrows=False, height=400,
                                               title=f"{ALGORITHMS[a]} · {r['cost']:,.1f}"),
                                 width="stretch", key=f"cmp_live_map_{a}")


# ---------------------------------------------------------------- page 5: complexity lab

THEORY = """
| Component | Time | Memory | Notes |
|---|---|---|---|
| Distance matrix | O(n²) | O(n²) | built once per instance |
| Clarke–Wright | O(n² log n) | O(n²) | n²/2 savings, sort, ≤ n−1 merges of O(n) |
| Classic Split (Prins) | O(n·L) | O(n) | L = max customers per route; O(n²) if L ~ n |
| K-bounded Split (ours) | O(K·n·L) | O(K·n) | K = Θ(n) for a fixed demand distribution → O(n²) for fixed L |
| Penalized K-bounded Split | O(K·n·L′), L′ ≤ 2L | O(K·n) | loads up to 2Q allowed |
| One GA generation | O(P·K·n·L) | O(P·n) | P children: OX O(n) + mutation O(n) + Split |
| Memetic overhead per child | O(passes · Σ L_r²) + 1 extra Split | O(n) | bounded 2-opt, 5 passes |
| TS neighbourhood size | n(n+K) + n²/2 + Σ L_r²/2 | — | relocate + swap + 2-opt |
| One TS iteration | O(n²) | O(n + tabu) | O(1) delta per move, O(n) to apply |
| Full re-evaluation per move | O(n) | O(n) | → O(n³) per TS iteration without deltas |
| Exact DP (tiny) | O(2ⁿ n² + K·3ⁿ) | O(K·2ⁿ) | Held–Karp + set partition |
"""


def page_complexity():
    st.markdown('<div class="md-hero">Complexity Lab</div>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["Theory vs measurement", "Split DP demo", "Delta evaluation demo"])
    with tab1:
        st.markdown(THEORY)
        data = read_csv("complexity.csv")
        if data is None:
            missing("Complexity measurements", "python main.py complexity")
        else:
            badge("SAVED MEASUREMENTS", "saved")
            colors = {"ts_iteration": ch.GREEN, "ga_generation": ch.BLUE, "mga_generation": ch.PURPLE,
                      "split_bounded_penalty": ch.AMBER, "split_bounded_strict": "#EAB308",
                      "split_classic": ch.MUTED, "delta_per_move": ch.GREEN, "full_per_move": ch.RED}
            slopes = read_csv("complexity_slopes.csv")
            slope_of = dict(zip(slopes["metric"], slopes["empirical_slope"])) if slopes is not None else {}
            def series(metrics):
                out = {}
                for m in metrics:
                    d = data[data["metric"] == m].sort_values("n")
                    if len(d):
                        label = f"{m} (slope {float(slope_of.get(m, float('nan'))):.2f})"
                        out[label] = (list(d["n"]), list(d["seconds"]), colors.get(m, ch.BLUE))
                return out
            c1, c2 = st.columns(2)
            c1.plotly_chart(ch.loglog_chart(series(["ts_iteration", "ga_generation", "mga_generation",
                                                    "split_bounded_penalty", "split_bounded_strict", "split_classic"]),
                                            title="Time per iteration / decode"), width="stretch", key="cx1")
            c2.plotly_chart(ch.loglog_chart(series(["delta_per_move", "full_per_move"]), title="Per evaluated move",
                                            y_title="seconds per move"), width="stretch", key="cx2")
            if slopes is not None:
                st.dataframe(slopes, hide_index=True, width="stretch")
                st.markdown('<div class="md-muted">Predicted slopes come from the table above (with K = Θ(n) and '
                            'L roughly constant). Differences come from Python overhead at small n, the early '
                            '<i>break</i> on capacity in Split, and the fact that the neighbourhood also grows with K.</div>',
                            unsafe_allow_html=True)
    with tab2:
        split_demo()
    with tab3:
        delta_demo()


def split_demo():
    st.markdown("A giant tour (chromosome) is cut into routes by a **shortest path in a DAG**: node *j* means "
                "\"the first *j* customers are served\"; an arc (*i*, *j*) is one drone serving tour positions "
                "*i*+1 … *j*, allowed only if their demand fits in Q. The cheapest path 0 → n is the optimal split.")
    c1, c2, c3 = st.columns(3)
    name = c1.selectbox("Instance", ["tiny-n7", "tiny-n8", "tiny-n9"], key="sd_inst")
    seed = c2.number_input("Permutation seed", 0, 9999, 3, key="sd_seed")
    order = c3.radio("Tour", ["random permutation", "sweep order"], key="sd_order", horizontal=True)
    instance, dist = get_instance(name), get_dist(name)
    n = len(instance["coords"]) - 1
    rng = random.Random(int(seed))
    tour = ga.sweep_tour(instance, rng) if order == "sweep order" else rng.sample(range(1, n + 1), n)
    st.dataframe(pd.DataFrame({"position": list(range(1, n + 1)), "customer": tour,
                               "demand": [instance["demands"][c] for c in tour]}).set_index("position").T,
                 width="stretch")
    arcs = ga.split_arcs(tour, instance, dist)
    cost, routes = ga.split_classic(tour, instance, dist)
    path = [0]
    for r in routes:
        path.append(path[-1] + len(r))
    st.plotly_chart(ch.split_dag_chart(n, arcs, path, [f"c{c} (q={instance['demands'][c]})" for c in tour]),
                    width="stretch", key="sd_dag")
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown(f"**{len(arcs)} feasible arcs** (Q = {instance['capacity']}). Optimal split cost "
                    f"**{cost:.1f}** with **{len(routes)} routes**:")
        for k, r in enumerate(routes):
            st.markdown(f"- Drone {k + 1}: Lab → {' → '.join(map(str, r))} → Lab "
                        f"(load {utils.route_load(r, instance['demands'])})")
        bounded_cost, bounded_routes, over = ga.split(tour, instance, dist)
        st.markdown(f"K-bounded Split (≤ {instance['K']} routes): **{fmt(bounded_cost)}** "
                    f"({'same' if abs(bounded_cost - cost) < 1e-9 else 'different'} result).")
        st.dataframe(pd.DataFrame([{"arc": f"({i},{j})", "positions": f"{i + 1}..{j}", "load": load,
                                    "cost": round(c, 1)} for i, j, c, load in arcs]),
                     hide_index=True, height=260, width="stretch")
    with c2:
        st.plotly_chart(ch.routes_map(instance, routes, height=430, show_labels=True, title="Resulting routes"),
                        width="stretch", key="sd_map")


def delta_demo():
    st.markdown("Tabu Search evaluates each move in **O(1)** from the few arcs it changes instead of recomputing "
                "the whole solution in O(n). Example: a random *relocate* move on the Clarke–Wright solution of A-n32-k5.")
    seed = st.number_input("Move seed", 0, 9999, 7, key="dd_seed")
    instance, dist = get_instance("A-n32-k5"), get_dist("A-n32-k5")
    routes = cw.clarke_wright(instance, dist)
    rng = random.Random(int(seed))
    r1, r2 = rng.sample(range(len(routes)), 2)
    p1 = rng.randrange(len(routes[r1]))
    p2 = rng.randrange(len(routes[r2]) + 1)
    u = routes[r1][p1]
    a, b = ts.neighbours(routes[r1], p1)
    c, e = ts.insertion_neighbours(routes[r2], p2)
    delta = ts.relocate_delta(routes, r1, p1, r2, p2, dist)
    after = [list(r) for r in routes]
    ts.apply_move(after, ("relocate", r1, p1, r2, p2))
    before_cost, after_cost = utils.solution_cost(routes, dist), utils.solution_cost(after, dist)
    st.latex(r"\Delta = \underbrace{d(a,b) - d(a,u) - d(u,b)}_{\text{remove } u}"
             r" + \underbrace{d(c,u) + d(u,e) - d(c,e)}_{\text{insert } u}")
    st.markdown(f"Move customer **u = {u}** from drone {r1 + 1} (between a = {a} and b = {b}) into drone {r2 + 1} "
                f"(between c = {c} and e = {e}); node 0 is the lab.")
    st.code(f"Δ = d({a},{b}) − d({a},{u}) − d({u},{b}) + d({c},{u}) + d({u},{e}) − d({c},{e})\n"
            f"  = {dist[a][b]} − {dist[a][u]} − {dist[u][b]} + {dist[c][u]} + {dist[u][e]} − {dist[c][e]}\n"
            f"  = {delta}\n\n"
            f"full recomputation: {after_cost} − {before_cost} = {after_cost - before_cost}", language=None)
    if abs(delta - (after_cost - before_cost)) < 1e-9:
        badge("O(1) delta equals the full O(n) recomputation", "ok")
    else:
        badge("MISMATCH", "bad")
    cx = read_csv("complexity_slopes.csv")
    if cx is not None:
        speed = cx[cx["metric"].str.startswith("speedup")]
        if len(speed):
            st.markdown("**Measured speed-up of delta evaluation over full re-evaluation (saved):**")
            st.dataframe(speed[["sizes", "values"]].rename(columns={"sizes": "n", "values": "full / delta"}),
                         hide_index=True)


# ---------------------------------------------------------------- page 6: bosphorus

def solution_metrics(routes, instance_with_penalty):
    loads = [utils.route_load(r, instance_with_penalty["demands"]) for r in routes]
    euclid = utils.euclidean_length(routes, instance_with_penalty)
    edges = utils.count_crossing_edges(routes, instance_with_penalty)
    return {"Euclidean flight distance": euclid,
            "Objective with P = 150": euclid + 150 * edges,
            "Crossing flights (edges)": edges,
            "Routes crossing the strait": utils.count_crossing_routes(routes, instance_with_penalty),
            "Drones used": len(routes),
            "Mean utilization": sum(loads) / (len(routes) * instance_with_penalty["capacity"])}


def page_bosphorus():
    st.markdown('<div class="md-hero">Bosphorus Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="md-sub">Same clinics, demands, capacity, fleet and time budgets — only the crossing '
                'penalty differs (P = 0 vs P = 150). Both solutions are evaluated under common measures.</div>',
                unsafe_allow_html=True)
    best = read_json("best_solutions.json") or {}
    p0 = best.get("bosphorus", {}).get("medidrone-p0", {})
    p150 = best.get("main", {}).get("medidrone", {})
    if not p0 or not p150:
        missing("The P = 0 / P = 150 results", "python main.py main && python main.py bosphorus && python main.py report")
        return
    badge("SAVED RESULTS — best solution over all algorithms and 10 seeds per setting", "saved")
    instance = get_instance("medidrone")
    pick = lambda slot: min(((v["cost"], k, v) for k, v in slot.items() if k in ALGORITHMS), key=lambda t: t[0])
    (c0, a0, e0), (c150, a150, e150) = pick(p0), pick(p150)
    m0, m150 = solution_metrics(e0["routes"], instance), solution_metrics(e150["routes"], instance)
    cols = st.columns(2)
    for col, label, (cost, alg, entry), m in [(cols[0], "P = 0", (c0, a0, e0), m0), (cols[1], "P = 150", (c150, a150, e150), m150)]:
        with col:
            ok, message = validated(entry["routes"], get_instance("medidrone-p0" if label == "P = 0" else "medidrone"), cost)
            validation_badge(ok, message)
            col.plotly_chart(ch.routes_map(instance, entry["routes"], show_arrows=False, height=560,
                                           title=f"{label}: best = {ALGORITHMS[alg]} (seed {entry['seed']})"),
                             width="stretch", key=f"bos_{label}")
    table = pd.DataFrame({"measure": list(m0.keys()), "P = 0 solution": list(m0.values()),
                          "P = 150 solution": list(m150.values())})
    st.dataframe(table.round(3), hide_index=True, width="stretch")
    d_euclid = m150["Euclidean flight distance"] - m0["Euclidean flight distance"]
    d_obj = m0["Objective with P = 150"] - m150["Objective with P = 150"]
    st.markdown(
        f"**Reading the measured trade-off.** Optimizing with the penalty reduces the number of crossing flights "
        f"from **{m0['Crossing flights (edges)']}** to **{m150['Crossing flights (edges)']}** "
        f"(crossing routes: {m0['Routes crossing the strait']} → {m150['Routes crossing the strait']}). "
        f"The pure flight distance changes by **{d_euclid:+,.1f}** "
        f"({100 * d_euclid / m0['Euclidean flight distance']:+.2f}%), while the penalized objective — the one the "
        f"operator actually pays — is **{d_obj:,.1f}** lower than if the P = 0 plan were flown. "
        f"Because the lab lies on the Asian side (x = 500), every route that serves European clinics must cross at "
        f"least twice, so the crossing count cannot fall below twice the number of routes serving Europe.")
    runs = []
    for experiment, name, label in [("bosphorus", "medidrone-p0", "P = 0"), ("main", "medidrone", "P = 150")]:
        for s in read_jsonl(f"solutions_{experiment}.jsonl"):
            if s["instance"] == name and s["feasible"] and s["routes"]:
                m = solution_metrics(s["routes"], instance)
                runs.append({"setting": label, "algorithm": s["algorithm"], **m})
    if runs:
        section("All runs (mean over seeds)")
        df = pd.DataFrame(runs).groupby(["setting", "algorithm"]).mean(numeric_only=True).round(2)
        st.dataframe(df, width="stretch")


# ---------------------------------------------------------------- page 7: research results

METHODOLOGY = """
- **Instances:** CVRPLIB Set A (A-n32-k5, A-n45-k6, A-n60-k9, A-n80-k10; distances rounded with TSPLIB *nint*),
  the team MediDrone instance (seed 11461, n = 100, P = 150) and three tiny instances (n = 7, 8, 9; exact optimum by DP).
- **Algorithms:** Clarke–Wright (deterministic, one run), GA, memetic GA, Tabu Search.
- **Protocol:** 10 independent runs per stochastic algorithm and instance, seeds 11461–11470 (recorded in every row);
  the same wall-clock budget for GA, MGA and TS: 10 s on every instance (chosen from convergence evidence;
  the assignment's 30 / 60 s are examples), 2 s on tiny instances;
  runs executed one after another in a single process.
- **Tuning** (separate from evaluation): A-n32-k5 only, tuning seeds 90001–90005, 15 s; tabu tenure ∈ {5, 10, 20, 30, 40},
  GA mutation rate ∈ {0.2, 0.5} × sweep fraction ∈ {0, 0.5}. The best mean cost is frozen in `tuned_params.json`.
- **Validation:** every reported solution passed the independent checker (each customer exactly once, capacity,
  at most K routes, cost recomputed from coordinates). Infeasible runs are kept and reported as infeasible.
- **Statistics:** two-sided Mann–Whitney U (independent samples), Holm correction over all comparisons, Cliff's delta effect size.
"""


def page_results():
    st.markdown('<div class="md-hero">Research Results</div>', unsafe_allow_html=True)
    badge("SAVED RESULTS from the formal experiments", "saved")
    tabs = st.tabs(["Benchmarks", "Tiny instances", "Tuning & mutation", "Statistics", "Memetic vs plain GA",
                    "Methodology & hardware", "Figures", "Downloads"])
    with tabs[0]:
        s = read_csv("summary_main.csv")
        s is None and missing("Main summary", "python main.py report")
        if s is not None:
            st.dataframe(s, hide_index=True, width="stretch")
    with tabs[1]:
        e = read_csv("tiny_exact.csv")
        s = read_csv("summary_tiny.csv")
        if e is None:
            missing("Exact tiny optima", "python main.py tiny")
        else:
            st.markdown("**Exact optima (Held–Karp + set-partition DP)**")
            st.dataframe(e, hide_index=True, width="stretch")
        if s is not None:
            st.dataframe(s, hide_index=True, width="stretch")
    with tabs[2]:
        t = read_csv("summary_tune.csv")
        m = read_csv("summary_mutation.csv")
        params = read_json("tuned_params.json")
        if params:
            st.markdown(f"**Frozen parameters:** `{json.dumps(params)}`")
        if t is not None:
            st.markdown("**Tuning (A-n32-k5, tuning seeds)**")
            st.dataframe(t, hide_index=True, width="stretch")
        else:
            missing("Tuning results", "python main.py tune && python main.py report")
        if m is not None:
            st.markdown("**Mutation operator sensitivity study (A-n45-k6, plain GA, 10 seeds, 10 s)**")
            st.dataframe(m, hide_index=True, width="stretch")
            for f in ["fig_mutation_study.png", "fig_tenure_study.png"]:
                if os.path.exists(os.path.join(FIGURES, f)):
                    st.image(os.path.join(FIGURES, f))
        else:
            missing("Mutation study", "python main.py mutation && python main.py report")
    with tabs[3]:
        s = read_csv("stats.csv")
        if s is None:
            missing("Statistical tests", "python main.py report")
        else:
            st.markdown("H₀: the two algorithms' cost distributions are equal; H₁: they differ (two-sided). "
                        "α = 0.05 after Holm correction. Cliff's δ < 0 means the first algorithm tends to be cheaper. "
                        "Statistical significance does not by itself mean a practically important difference — compare "
                        "the medians as well.")
            st.dataframe(s, hide_index=True, width="stretch")
    with tabs[4]:
        s = read_csv("summary_main.csv")
        stats = read_csv("stats.csv")
        if s is None:
            missing("Main summary", "python main.py report")
        else:
            sub = s[s["algorithm"].isin(["GA", "MGA"])][["instance", "algorithm", "best", "mean", "std", "mean_gap_pct",
                                                         "mean_iterations"]]
            st.dataframe(sub, hide_index=True, width="stretch")
            if stats is not None:
                st.dataframe(stats[stats["comparison"] == "GA vs MGA"], hide_index=True, width="stretch")
    with tabs[5]:
        st.markdown(METHODOLOGY)
        path = os.path.join(RESULTS, "hardware.txt")
        if os.path.exists(path):
            with open(path) as f:
                st.code(f.read().strip().split("\n\n")[0], language=None)
    with tabs[6]:
        if not os.path.isdir(FIGURES):
            missing("Figures", "python main.py report")
        else:
            for f in sorted(os.listdir(FIGURES)):
                if f.endswith(".png"):
                    st.markdown(f"**{f}**")
                    st.image(os.path.join(FIGURES, f))
    with tabs[7]:
        files = sorted(f for f in os.listdir(RESULTS) if f.endswith(".csv")) if os.path.isdir(RESULTS) else []
        if not files:
            missing("CSV files", "python main.py all")
        for f in files:
            with open(os.path.join(RESULTS, f), "rb") as handle:
                st.download_button(f"Download {f}", handle.read(), file_name=f, mime="text/csv", key=f"dl_{f}")


# ---------------------------------------------------------------- navigation

def main():
    sidebar()
    pages = [
        st.Page(page_overview, title="Overview", url_path="overview", default=True),
        st.Page(page_live, title="Live Optimization", url_path="live"),
        st.Page(page_explorer, title="Route Explorer", url_path="routes"),
        st.Page(page_compare, title="Algorithm Comparison", url_path="compare"),
        st.Page(page_complexity, title="Complexity Lab", url_path="complexity"),
        st.Page(page_bosphorus, title="Bosphorus Analysis", url_path="bosphorus"),
        st.Page(page_results, title="Research Results", url_path="results"),
    ]
    st.navigation(pages).run()


if __name__ == "__main__":          # `streamlit run app.py` runs the file as __main__
    main()
