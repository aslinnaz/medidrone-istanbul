"""
main.py - single entry point.

    python main.py generate                      # (re)create data/generated/*.json
    python main.py solve A-n32-k5 TS 1 10        # one validated run: instance algorithm [seed] [seconds]
    python main.py demo                          # CW + GA + TS on A-n32-k5 (Milestone 2 demo)
    python main.py tune                          # tenure + GA tuning on A-n32-k5 (~11 min)
    python main.py tiny                          # exact optimum vs metaheuristics (~3 min)
    python main.py main                          # main experiment, 10 s per run (~25 min)
    python main.py mutation                      # mutation operator study (~4 min)
    python main.py bosphorus                     # MediDrone with P = 0 (~5 min)
    python main.py complexity                    # Task 6 timing (a few minutes)
    python main.py report                        # tables, statistics, figures from saved CSVs
    python main.py all                           # everything above, in order (~55 min from scratch, resumable)
    python main.py smoke                         # whole pipeline with tiny budgets -> results/smoke/

Every experiment is resumable: start the same command again after an interruption.

"""

import sys

import experiments

PIPELINE = ["tune", "tiny", "main", "mutation", "bosphorus", "complexity"]


def run_step(step):
    if step == "tune":
        experiments.experiment_tune()
    elif step == "tiny":
        experiments.experiment_tiny()
    elif step == "main":
        experiments.experiment_main()
    elif step == "mutation":
        experiments.experiment_mutation()
    elif step == "bosphorus":
        experiments.experiment_bosphorus()
    elif step == "complexity":
        experiments.experiment_complexity()


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    command = args[0]
    if command == "generate":
        import instance
        instance.generate_all()
    elif command == "solve":
        if len(args) < 3:
            print("usage: python main.py solve <instance> <CW|GA|MGA|TS> [seed] [seconds]")
            return
        experiments.configure()
        seed = int(args[3]) if len(args) > 3 else 1
        budget = float(args[4]) if len(args) > 4 else 10.0
        experiments.solve_once(args[1], args[2], seed, budget)
    elif command == "demo":
        experiments.configure()
        for algorithm in ["CW", "GA", "TS"]:
            experiments.solve_once("A-n32-k5", algorithm, 1, 10.0)
    elif command in PIPELINE:
        experiments.configure()
        experiments.save_hardware_info()
        run_step(command)
    elif command == "report":
        experiments.configure()
        import analysis
        analysis.run_all()
    elif command in ("all", "smoke"):
        experiments.configure(smoke=(command == "smoke"))
        experiments.save_hardware_info()
        for step in PIPELINE:
            print(f"=== {step} ===", flush=True)
            run_step(step)
        import analysis
        analysis.run_all()
    else:
        print(f"unknown command {command!r}\n")
        print(__doc__)


if __name__ == "__main__":
    main()
