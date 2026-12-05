# Evidence for the 10-second budget (2026-12-05)

The assignment gives 30 s (n ≤ 50) / 60 s (n > 50) as *examples*. The team asked for the shortest budget that still
gives meaningful solution quality, so that the remaining pipeline finishes in about 40 minutes.
Decision: **10 s per GA / MGA / TS run on every instance**, the same for all three algorithms.

## Evidence used
1. **Tuning runs** (`results/runs_tune.csv`, A-n32-k5, tuning seeds 90001–90005, 15 s; best-so-far read from the
   stored histories). TS tenure 20, mean of 5 seeds: 801.4 at 5 s, 792.8 at 10 s, 784.2 at 15 s. GA: 833.6 / 831.0 / 829.0.
   Tenure 20 is the best tenure at 5 s, 10 s and 15 s. For the GA, the chosen setting (pm 0.2, sweep fraction 0.5) is
   also the best at 10 s (831.0 vs 833.0 for the next one); at 5 s the variant without sweep tours was 0.6 lower
   (833.0 vs 833.6), a negligible difference. So the frozen `tuned_params.json` remains appropriate for 10 s.
2. **Tiny runs** (`results/runs_tiny.csv`, 2 s): all 90 GA / MGA / TS runs reach the exact optimum in < 0.01 s.
3. **Pilot** (this folder): one run of 30 s per algorithm on A-n45-k6, A-n80-k10 and MediDrone, seed 90001 (a tuning
   seed, not an evaluation seed). Best feasible cost at a given time:

| Instance | Alg. | 5 s | 10 s | 30 s | last improvement |
|---|---|---|---|---|---|
| A-n45-k6 (BKS 944) | TS | 953 | 953 | 953 | 1.3 s |
| | GA | 1060 | 1014 | 975 | 14.6 s |
| | MGA | 1137 | 1077 | 1077 | 8.5 s |
| A-n80-k10 (BKS 1763) | TS | 1807 | 1801 | 1797 | 10.2 s |
| | GA | 1840 | 1840 | 1839 | 13.0 s |
| | MGA | 1837 | 1837 | 1835 | 29.3 s |
| MediDrone (no BKS) | TS | 17634 | 17612 | 17591 | 11.9 s |
| | GA | 17846 | 17846 | 17846 | 0 s (= CW seed) |
| | MGA | 17838 | 17838 | 17838 | 0 s |

Interpretation: TS gains at most 0.4 percentage points of gap between 10 s and 30 s; the GA on A-n45-k6 is still in
its start phase at 5 s (gap 12.3%), but at 10 s (7.4%) it has clearly separated from its initial population.
10 s is therefore the shortest budget that still shows the qualitative behaviour of every algorithm.

## Limitations of this evidence (state them in the report)
- **One seed per instance** for the larger instances (A-n45-k6, A-n80-k10, MediDrone); A-n60-k9 was not piloted.
  The curves of a single run can be atypical.
- The three pilot instances ran **in three parallel processes** (Apple M4, 4 performance + 6 efficiency cores),
  so their timings are less precise than those of the sequential final runs.
- The final results at 10 s **underestimate** what the algorithms reach with 30–60 s, especially for the GA and MGA,
  which were still improving on A-n45-k6 at 14.6 s and on A-n80-k10 at 29.3 s. Conclusions are about a
  10-second decision budget, not about the asymptotic quality of the methods.
- Tuning used 15 s, the evaluation 10 s. The rankings above suggest that the choice is the same, but tuning was not
  repeated at 10 s.

## GA diagnosis (why the GA does not beat Clarke–Wright on n ≥ 60)
Checked on 2026-12-05 before the final runs (diagnostic script runs, 10 s, seed 90002, not stored as results):
- Correctness: the K-bounded Split equals brute force on 300 random tours (tiny-n8); decoding the CW giant tour
  reproduces the CW cost exactly on every instance where CW uses ≤ K routes; OX and all three mutations returned a
  valid permutation in 20 000 random cases; the best solution never gets worse (tracked separately, elitism of 2).
- Behaviour: **without** the CW seed the GA does optimize (MediDrone: best of the initial population 22 015 → 20 975;
  A-n32-k5: 1225 → 807, better than CW = 842), but on n = 80–100 it is still 13–17% above CW after the budget.
  **With** the CW seed, the CW individual survives as an elite, but its OX children with much weaker partners are all
  worse (best child 18 346 vs CW 17 846), and the population stays fully diverse (diversity 1.00).
- Verdict: **no implementation error was found; it is a genuine performance limitation** of a pure GA (and of a
  memetic GA whose local search, intra-route 2-opt, cannot move customers between drones) under a short budget.
  Prins (2004) obtains good results only with a stronger local search that includes inter-route moves.
