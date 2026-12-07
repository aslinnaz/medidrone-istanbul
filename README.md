
# MediDrone Istanbul

CMP3005 – Analysis of Algorithms  
Bahçeşehir University | Fall 2026–2027

## Team Members

- Aslı Naz Barutçu – 2366976
- Dilara Babayağmur – 2201639
- Koralp Kum – 2202846

## Overview

MediDrone Istanbul addresses medical drone delivery optimization across the Bosphorus using the Capacitated Vehicle Routing Problem (CVRP).

The project compares different optimization algorithms in terms of solution quality, execution time and computational complexity.

## Implemented Algorithms

- Clarke–Wright Savings (CW)
- Genetic Algorithm (GA)
- Memetic Genetic Algorithm (MGA)
- Tabu Search (TS)
- Exact solver for small instances

## Installation

```bash
git clone https://github.com/aslinnaz/medidrone-istanbul.git
cd medidrone-istanbul
pip install -r requirements.txt
```

## Interactive Application

```bash
streamlit run app.py
```

The application includes interactive route visualization, live algorithm execution, performance comparisons and research results.

Live demo: https://medidrone-istanbul.streamlit.app/

## Experimental Setup

- Four CVRPLIB benchmark instances
- Custom Istanbul instance with 100 customers
- Team-specific random seed: 11461
- 10 independent runs per stochastic algorithm
- Equal wall-clock optimization budgets
- Exact optimum validation for instances with 7, 8 and 9 customers

## Reproducing Results

Run the complete experimental pipeline:

```bash
python main.py all
```

Individual experiments:

```bash
python main.py generate
python main.py tune
python main.py tiny
python main.py main
python main.py mutation
python main.py bosphorus
python main.py complexity
python main.py report
```

Raw experimental data, summary tables and figures are available in the `results/` directory.

Completed experiments are skipped automatically. To reproduce all experiments from scratch, back up and move the existing `results/` directory before execution.

## Testing

```bash
python test_algorithms.py
python test_app.py
```

## Additional Contributions

- Memetic GA with 2-opt local search
- Approximation algorithm analysis
- Statistical significance testing
- Parameter sensitivity analysis
- Empirical complexity analysis
- Interactive research dashboard

## Main Findings

Tabu Search achieved the lowest mean solution cost across all main instances. All three metaheuristics reached the exact optimum on every tiny-instance run.

Detailed results and theoretical analyses are provided in the project report.

## AI Assistance

AI tools supported project planning, initial implementation drafts, debugging and technical explanations. Further details are provided in Appendix B of the project report.


