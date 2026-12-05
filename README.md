# CMP3005 Term Project – MediDrone Istanbul (CVRP)

Clarke–Wright, Genetic Algorithm with Split, memetic GA and Tabu Search for the Capacitated Vehicle
Routing Problem, plus an exact solver for tiny instances and a Streamlit demo app.

- Team seed **11461** = 6976 + 1639 + 2846 (last four digits of the student IDs 2366976, 2201639, 2202846).
- TEAM-TODO: member names, course section, GitHub link.
- **Authorship:** all code in this repository was implemented by the AI assistant Claude (Anthropic) on
  2026-12-05 at the team's request. See `report/AI_USAGE_LOG.md`, which also flags a discrepancy with
  Section 7 of the assignment that the team must resolve with the instructor.
- No VRP / metaheuristic solver library is used (no OR-Tools, VROOM, HGS-CVRP, PyVRP, jMetal).
  The algorithm modules use only the Python standard library.

---

## 1. Setup (once)

Python 3.10 or newer (tested with 3.14.3 on macOS / Apple M4).

```bash
cd AlgorithmProject
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below assume the virtual environment is active (`python` = `.venv/bin/python`).

## 2. Check that everything works

```bash
python test_algorithms.py     # 46 correctness tests of the algorithms
python test_app.py            # 6 headless tests of the Streamlit app (starts a server on port 8599)
python main.py solve A-n32-k5 TS 1 10    # one validated run: instance, algorithm, seed, seconds
```

Every test file prints `PASS`/`FAIL` per test and a final count; no pytest is needed.

## 3. Instances

```bash
python main.py generate       # re-creates data/generated/*.json (deterministic, already committed)
```

| Instance | n | Q | K | Reference value | Source |
|---|---|---|---|---|---|
| A-n32-k5 | 31 | 100 | 5 | 784 (optimal) | CVRPLIB Set A |
| A-n45-k6 | 44 | 100 | 6 | 944 (optimal) | CVRPLIB Set A |
| A-n60-k9 | 59 | 100 | 9 | 1354 (BKS) | CVRPLIB Set A |
| A-n80-k10 | 79 | 100 | 10 | 1763 (BKS) | CVRPLIB Set A |
| medidrone | 100 | 100 | 17 | none (only the best value we observed) | ours, seed 11461, Bosphorus P = 150 |
| medidrone-p0 | 100 | 100 | 17 | none | same instance, P = 0 (Bosphorus study) |
| tiny-n7 / n8 / n9 | 7–9 | 50 | 4 | exact optimum by our DP | ours, seeds 11468–11470 |

## 4. Reproduce all results

### Smoke mode (a few minutes): the whole pipeline with tiny budgets
```bash
python main.py smoke          # everything -> results/smoke/  (2 seeds, 5% of the time budgets)
```
Use this to check the pipeline end to end. **Smoke numbers are not research results.**

### Full academic mode (≈ 55 min from scratch: tune 11 + tiny 3 + main 25 + mutation 4 + bosphorus 5 + complexity ≈ 5 + report 1; run on a plugged-in laptop and do not use the machine meanwhile)
```bash
python main.py all            # tune -> tiny -> main -> mutation -> bosphorus -> complexity -> report
```
or one step at a time:

| Command | What it does | Time | Output in `results/` |
|---|---|---|---|
| `python main.py tune` | TS tenure ∈ {5,10,20,30,40}, GA pm ∈ {0.2,0.5} × sweep-init ∈ {0,0.5}; A-n32-k5 only, tuning seeds 90001–90005, 15 s | 11 min | `runs_tune.csv`, `tuned_params.json` |
| `python main.py tiny` | exact DP optimum, then CW + GA/MGA/TS × 10 seeds, 2 s | 3 min | `tiny_exact.csv`, `runs_tiny.csv` |
| `python main.py main` | 5 instances × {CW, GA, MGA, TS} × seeds 11461–11470; 10 s per GA / MGA / TS run | 25 min | `runs_main.csv` |
| `python main.py mutation` | plain GA, swap / inversion / insertion, A-n45-k6, 10 seeds, 10 s (the swap runs are copied from `main`: identical configuration) | 4 min | `runs_mutation.csv` |
| `python main.py bosphorus` | medidrone with P = 0, all algorithms, 10 seeds, 10 s | 5 min | `runs_bosphorus.csv` |
| `python main.py complexity` | time per GA/MGA generation, TS iteration, Split decode, delta vs full evaluation, n = 25/50/100/200 | ~5 min | `complexity.csv` |
| `python main.py report` | summaries, statistics, figures (no new runs) | 1 min | see below |

The evaluation runs use the parameters frozen in `results/tuned_params.json`; tuning seeds and evaluation
seeds do not overlap.

**Why 10 s?** The assignment's 30 s / 60 s are examples. A convergence pilot (`results/pilot_budget/README.md`)
showed that most improvement happens within the first 10 s; its limitations (one seed per instance) are listed there.
Runs made earlier with 30 s budgets are kept in `results/archive_30s/` and are **not** used anywhere.

### Resume after an interruption
Run **the same command again**. Each finished run is a row in `runs_<experiment>.csv`; rows whose
(instance, algorithm, variant, seed) are already there are skipped. A run that was interrupted halfway
is simply executed again.

### What the report step writes
| File | Content |
|---|---|
| `summary_<experiment>.csv` | best / mean / std / median cost, mean gap, runtime, feasibility rate, optimum hits, vehicles, iterations |
| `stats.csv` | Mann–Whitney U (two-sided): U, p, Holm-adjusted p, Cliff's δ and magnitude, decision at α = 0.05 |
| `complexity_slopes.csv` | fitted log–log slopes vs the predicted exponents, delta speed-up |
| `bosphorus_comparison.csv` | P = 0 vs P = 150 solutions under one common objective (Euclidean length + 150 per crossing) |
| `best_solutions.json` | best validated route set per instance and algorithm |
| `tables.md` | all report tables in Markdown |
| `figures/*.png` | instance map, convergence (A-n45-k6, medidrone), routes, Bosphorus, complexity, mutation, tenure, gap boxplots |
| `runs_*.csv`, `solutions_*.jsonl` | raw data: one row per run (seed, config, cost, gap, time, iterations, feasibility, check message) and the routes and history of every run |
| `hardware.txt` / `hardware.json` | CPU, memory, OS, Python and package versions, power source |

Each reported cost was checked by `utils.check_solution`: every customer exactly once, capacity, at most K
routes, and cost recomputed from the coordinates. A failed check is stored as `feasible = 0`, never dropped.

## 5. Demo app

```bash
streamlit run app.py          # opens http://localhost:8501
```
Works offline and needs no API key. Pages: Overview, Live Optimization, Route Explorer, Algorithm Comparison,
Complexity Lab, Bosphorus Analysis, Research Results. Live runs are labelled **LIVE**; numbers loaded from
`results/` are labelled **SAVED**. See `DEMO_GUIDE.md` for the presentation script.

## 6. Files

| File | Content |
|---|---|
| `instance.py` | CVRPLIB parser, MediDrone and tiny instance generators, JSON save/load |
| `utils.py` | distances (TSPLIB rounding, Bosphorus penalty), costs, **independent feasibility checker** |
| `clarke_wright.py` | Clarke–Wright savings, fleet repair, start solution for TS |
| `exact_solver.py` | exact DP (Held–Karp per subset + set partition into ≤ K routes) |
| `genetic_algorithm.py` | GA: giant tour, classic / K-bounded / penalized Split, OX, 3 mutations, elitism; memetic GA |
| `tabu_search.py` | TS: relocate, swap, 2-opt; O(1) deltas; arc tabu list; aspiration; adaptive penalty |
| `experiments.py` | experiment definitions, resumable runner, validation, hardware info |
| `analysis.py` | summaries, Mann–Whitney U + Holm, complexity slopes, matplotlib figures, tables |
| `main.py` | command-line entry point (`python main.py` lists all commands) |
| `app.py`, `app_charts.py`, `.streamlit/config.toml` | Streamlit demo app |
| `test_algorithms.py`, `test_app.py` | tests |
| `data/benchmarks/` | Set A `.vrp`, optimal `.sol` for A-n32-k5 and A-n45-k6, `bks.csv` |
| `data/generated/` | medidrone and tiny instances (JSON, with seed and generator settings) |
| `report/` | report draft, requirement checklist, oral-defense guide, AI usage log |

## 7. Data provenance

- Set A (Augerat et al., 1995) `.vrp` files and the optimal solutions of A-n32-k5 and A-n45-k6 were downloaded
  on 2026-12-04 from the VRP Web mirror
  (https://neo.lcc.uma.es/vrp/vrp-instances/capacitated-vrp-instances/, `A-VRP.zip`, `A-VRP-sol.zip`),
  because the CVRPLIB server (galgos.inf.puc-rio.br) could not be reached that day. The A-n32-k5 instance and
  solution are identical (except one comment line) to the CVRPLIB copy in the PyVRP/VRPLIB test data.
- BKS: 784 and 944 were recomputed from the solution files with our checker. 1354 and 1763 come from
  Sinno et al. (2023, arXiv:2309.05564), Table I. The `COMMENT` lines of A-n60-k9 / A-n80-k10 show older values
  (1408, 1764), which are **not** used. TEAM-TODO: confirm with the CVRPLIB `.sol` files when the site is reachable.

SHA-256 of the benchmark files:
```
b76d3f4a452fde2a6a005d58b01d39590be9c95bef2792a19002b7b770de9f6e  A-n32-k5.vrp
392fa7d60d53a17a8e7c6620390829363cc738fb889803168acb615d13f9c2a4  A-n32-k5.sol
1e33ab0d64b6cc757b315f9b6f84a1cb0fa6ede677fcd4244b940dca6486b823  A-n45-k6.vrp
1b5e9d88058ec40c5bbe191a32217e8e68cf6500d75fa584605733de80a38877  A-n45-k6.sol
405df6c0caf9fad17cf1fb768232ae722f352def9a880e84d72106cffb7b3eeb  A-n60-k9.vrp
35a3c5ec6b8ee01ca0c3964248df53a1dec7bc368960ece48c7b0b06e8456656  A-n80-k10.vrp
```

## 8. Troubleshooting
- `ModuleNotFoundError: streamlit` → the virtual environment is not active (`source .venv/bin/activate`).
- Port 8501 busy → `streamlit run app.py --server.port 8502`.
- App pages say "no saved results" → run `python main.py all`. The app reads only `results/`, never
  `results/smoke/`, so smoke numbers cannot appear in the demo by accident. Live optimization works without saved results.
- Timing numbers differ between machines. Compare only runs from the same `hardware.txt`.
