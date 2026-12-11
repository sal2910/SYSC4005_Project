"""Writes the record of random seeds used by the experiments: results/seeds.csv

    python record_seeds.py               # 30 replications, master seed 4005 (the reported experiments)
    python record_seeds.py --n 10        # the pilot (the first 10 rows of the 30)
    python record_seeds.py --check       # confirm results/seeds.csv still matches the procedure

One row per replication. Every experiment (pilot, baseline, every policy, every demand level)
uses these same replication seeds, in this order. See SEEDS.md for the full procedure.
"""
import argparse
import csv
import os
import platform

import numpy as np

from experiments import MASTER_SEED, RESULTS_DIR

PATH = os.path.join(RESULTS_DIR, "seeds.csv")
FIELDS = ["rep", "master_seed", "entropy", "spawn_key", "fingerprint", "numpy_version", "python_version"]


def seed_rows(n, master_seed):
    """Derives the replication seeds exactly as run_config() does and describes each one."""
    rows = []
    for rep, child in enumerate(np.random.SeedSequence(master_seed).spawn(n)):
        words = child.generate_state(4)          # four 32-bit words that identify this seed
        rows.append({
            "rep": rep,
            "master_seed": master_seed,
            "entropy": child.entropy,
            "spawn_key": "(" + ", ".join(str(k) for k in child.spawn_key) + ",)",
            "fingerprint": "-".join(f"{w:08x}" for w in words),
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Record the replication seeds")
    parser.add_argument("--n", type=int, default=30, help="number of replications")
    parser.add_argument("--seed", type=int, default=MASTER_SEED, help="master seed")
    parser.add_argument("--check", action="store_true", help="compare the saved file with the procedure")
    args = parser.parse_args()

    rows = seed_rows(args.n, args.seed)

    if args.check:
        with open(PATH, newline="") as f:
            saved = list(csv.DictReader(f))
        same = [(r["rep"], r["spawn_key"], r["fingerprint"]) for r in saved[:args.n]] == \
               [(str(r["rep"]), r["spawn_key"], r["fingerprint"]) for r in rows]
        print("seeds.csv matches the seed-generation procedure" if same else "MISMATCH")
        raise SystemExit(0 if same else 1)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {PATH} ({len(rows)} replications, master seed {args.seed})")


if __name__ == "__main__":
    main()