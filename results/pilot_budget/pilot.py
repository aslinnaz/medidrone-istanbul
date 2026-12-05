"""
Budget pilot (2026-12-05): one 30 s run of TS, GA and MGA with TUNING seed 90001.
Run from the project root:  python results/pilot_budget/pilot.py A-n45-k6
Writes results/pilot_budget/<instance>.json. Not part of the evaluation.
Authorship: written by Claude (AI assistant) at the team's request.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

import clarke_wright as C
import experiments as E
import instance as I
import utils as U

name = sys.argv[1]
E.configure()
inst = I.load_instance(name)
d = U.distance_matrix(inst)
start, how = C.initial_solution(inst, d)
out = {"instance": name, "cw": U.solution_cost(C.clarke_wright(inst, d), d), "start": how, "runs": {}}
for alg in ["TS", "GA", "MGA"]:
    r = E.run_algorithm(alg, inst, d, 90001, 30.0, start, E.tuned_params())
    ok, msg = E.validate(r, inst)
    out["runs"][alg] = {"feasible": ok, "cost": r["cost"], "history": r["history"], "iterations": r["iterations"]}
with open(os.path.join(HERE, f"{name}.json"), "w") as f:
    json.dump(out, f)
print(name, "done")
