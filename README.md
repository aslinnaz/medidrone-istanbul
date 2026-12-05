# MediDrone Istanbul

CMP3005 – Analysis of Algorithms Term Project

This project focuses on solving the Capacitated Vehicle
Routing Problem (CVRP) for medical drone deliveries in
Istanbul. The aim is to minimize the total delivery cost
while considering drone capacity and Bosphorus crossings.

## Algorithms

- Clarke–Wright Savings
- Genetic Algorithm (GA)
- Memetic Genetic Algorithm
- Tabu Search
- Exact solver for small instances

## Dataset

The project uses four CVRPLIB benchmark instances and
a generated MediDrone instance with 100 clinics.

## Installation

Python 3.10 or newer is required.

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

The application includes interactive route visualization,
live optimization, algorithm comparison, complexity analysis
and Bosphorus penalty analysis.

## Experiments

To reproduce the experimental results:

```bash
python main.py all
```

Experimental results, tables and graphs are available
in the `results/` folder.

## Testing

```bash
python test_algorithms.py
python test_app.py
```

## Technologies

- Python
- Streamlit
- Plotly
- Matplotlib
- NumPy
- SciPy


## Course

Bahçeşehir University

CMP3005 – Analysis of Algorithms

Fall 2026–2027
