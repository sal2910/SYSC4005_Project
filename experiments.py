"""Experiment driver.  Examples:
    python experiments.py pilot --n 10
    python experiments.py baseline --n 30
    python experiments.py alternatives --n 30
    python experiments.py sensitivity --n 30
Add --workers 4 to spread replications over 4 processes (results are identical).
Replication-level output is written to results/*.csv (needed for the submission package).

Seeding procedure
-----------------
Replication i of every experiment uses child i of np.random.SeedSequence(MASTER_SEED).spawn(n).
  * Children are statistically independent, so replications are independent.
  * Spawning is deterministic and prefix-stable: the first 10 replications of a 30-replication
    run are exactly the pilot's 10 replications.
  * Every policy and every demand level reuses the same children (common random numbers), so
    alternatives face the same passengers and can be compared with paired differences.
The master seed and replication number are stored in every CSV row.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat

import numpy as np
import pandas as pd

from Model import run_one
from Stats import paired_diff, reps_needed, summarize
from config import Config

MASTER_SEED = 4005
RESULTS_DIR = "results"

# Primary decision area: how up to six check-in counters are split between business and coach
# passengers. Name -> (business counters, coach counters). Security stays at its baseline.
POLICIES = {
    "1B+3C (baseline)": (1, 3),
    "1B+4C": (1, 4),
    "1B+5C": (1, 5),
    "2B+3C": (2, 3),
    "2B+4C": (2, 4),
}
BASELINE = "1B+3C (baseline)"

# Sensitivity factor: commuter arrival rate in passengers per hour (low, baseline, high)
SENS_LEVELS = (30.0, 40.0, 50.0)

# Measures printed for the baseline (all of them are also saved in the summary CSV)
REPORT_MEASURES = [
    "ci_coach_wait", "ci_biz_wait", "ci_coach_mean_q", "ci_coach_max_q", "ci_biz_max_q",
    "sec_coach_wait", "sec_biz_wait", "sec_coach_mean_q", "sec_coach_max_q",
    "ci_util_all", "ci_biz_util", "ci_coach_util", "sec_util_all",
    "pct_caught", "pct_missed", "refund_count", "refund_value",
    "comm_gate_wait", "comm_left_behind", "comm_boarded",
    "ticket_revenue", "flight_cost", "staff_cost", "staff_ratio", "profit",
]


def run_config(cfg, n, master_seed=MASTER_SEED, workers=1) -> pd.DataFrame:
    """
    Runs the experiment and stores data in a dataframe.

    :param cfg: Simulation configuration
    :param n: Number of independent replications
    :param master_seed: Master seed; replication i uses child i of SeedSequence(master_seed)
    :param workers: Number of processes (1 = run in this process)
    :return: a DataFrame containing all experiment data, one row per replication
    """
    seeds = np.random.SeedSequence(master_seed).spawn(n)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(run_one, repeat(cfg), seeds,
                                 chunksize=max(1, n // (4 * workers))))
    else:
        rows = [run_one(cfg, s) for s in seeds]

    df = pd.DataFrame(rows)
    df.insert(0, "rep", range(n))
    df.insert(1, "master_seed", master_seed)
    return df


def alt_config(ci_business, ci_coach, base=None, **changes) -> Config:
    """Alternative configuration for experiments. Specifically for the number of baseline
    business and coach servers at the check-in counter.

    Can have up to 6 total check-in counters.

    :param base: Configuration to start from (the baseline Config if omitted)
    :param changes: Any other Config fields to change, e.g. comm_rate=50.0
    """
    cfg = replace(base or Config(), ci_business=ci_business, ci_coach=ci_coach, **changes)

    if ci_business + ci_coach > cfg.max_checkin_counters:
        raise ValueError(f"{ci_business} + {ci_coach} check-in counters exceeds the limit "
                         f"of {cfg.max_checkin_counters}.")
    return cfg


def save(df, name):
    """Saves results to a csv file.

    :param df: Dataframe
    :param name: Name of frame (the file is results/<name>.csv)
    :return: path of the file that was written"""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------------------
# Helpers for the multi-policy experiments
# ---------------------------------------------------------------------------------------
def run_policies(n, master_seed, workers, base=None) -> pd.DataFrame:
    """Runs every policy with the same seeds. Adds a 'policy' column."""
    frames = []

    for name, (business, coach) in POLICIES.items():
        df = run_config(alt_config(business, coach, base), n, master_seed, workers)
        df.insert(2, "policy", name)
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def kpi_table(df, by) -> pd.DataFrame:
    """Mean and 95% CI of the principal KPIs for each group of rows."""
    parts = []

    for key, group in df.groupby(by, sort=False):
        labels = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        table = summarize(group)

        for col in reversed(by):
            table.insert(0, col, labels[col])
        parts.append(table)

    return pd.concat(parts, ignore_index=True)


def paired_table(df, level_col=None) -> pd.DataFrame:
    """Paired difference (policy - baseline) in the principal KPIs, replication by replication."""
    parts = []
    levels = [None] if level_col is None else list(df[level_col].unique())

    for level in levels:
        sub = df if level is None else df[df[level_col] == level]
        base = sub[sub["policy"] == BASELINE]

        for name in sub["policy"].unique():
            if name == BASELINE:
                continue

            table = paired_diff(base, sub[sub["policy"] == name])
            table.insert(0, "policy", name)
            if level is not None:
                table.insert(0, level_col, level)
            parts.append(table)

    return pd.concat(parts, ignore_index=True)


def show(title, table):
    print(f"\n=== {title} ===")
    print(table.round(3).to_string(index=False))


def finite_measures(df):
    """Numeric result columns that are finite in every replication."""
    skip = {"rep", "master_seed"}
    return [c for c in df.columns
            if c not in skip and pd.api.types.is_numeric_dtype(df[c]) and np.isfinite(df[c]).all()]


# ---------------------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------------------
def pilot(args):
    df = run_config(Config(), args.n, args.seed, args.workers)
    print("wrote", save(df, "pilot"))

    show(f"Pilot, baseline, n = {args.n}: principal KPIs with 95% CI", summarize(df))

    need = reps_needed(df)
    show("Replications needed (5% relative half-width; 1 percentage point for pct_missed)", need)
    print(f"\nLargest requirement: {int(np.nanmax(need['reps_needed']))} replications "
          f"(pilot used {args.n}). Use one common n for every experiment.")


def baseline(args):
    df = run_config(Config(), args.n, args.seed, args.workers)
    print("wrote", save(df, "baseline"))

    show(f"Baseline, n = {args.n}: principal KPIs with 95% CI", summarize(df))

    measures = [m for m in REPORT_MEASURES if m in finite_measures(df)]
    full = summarize(df, cols=measures)
    print("wrote", save(full, "baseline_summary"))
    show("Baseline: all required measures (mean, SD, 95% CI)", full)

    print(f"\nStaffing cost within {Config().staff_limit:.0%} of ticket revenue in "
          f"{100 * df['staff_ok'].mean():.0f}% of replications "
          f"(mean ratio {100 * df['staff_ratio'].mean():.2f}%).")


def alternatives(args):
    df = run_policies(args.n, args.seed, args.workers)
    print("wrote", save(df, "alternatives"))

    show(f"Check-in allocation policies, n = {args.n}: principal KPIs with 95% CI",
         kpi_table(df, ["policy"]))

    paired = paired_table(df)
    print("wrote", save(paired, "alternatives_paired"))
    show("Paired difference vs baseline (policy - baseline), 95% CI", paired)


def sensitivity(args):
    frames = []

    for level in args.levels:
        base = replace(Config(), comm_rate=level)
        df = run_policies(args.n, args.seed, args.workers, base)
        df.insert(2, "comm_rate", level)
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    print("wrote", save(df, "sensitivity"))

    show(f"Sensitivity to commuter arrival rate, n = {args.n}: principal KPIs with 95% CI",
         kpi_table(df, ["comm_rate", "policy"]))

    paired = paired_table(df, "comm_rate")
    print("wrote", save(paired, "sensitivity_paired"))
    show("Paired difference vs baseline policy at each demand level", paired)


def main():
    """Runs experiments."""
    parser = argparse.ArgumentParser(description="SFMA simulation experiments")
    parser.add_argument("mode", choices=["pilot", "baseline", "alternatives", "sensitivity"])
    parser.add_argument("--n", type=int, default=30, help="replications per configuration")
    parser.add_argument("--seed", type=int, default=MASTER_SEED, help="master seed")
    parser.add_argument("--workers", type=int, default=1, help="worker processes")
    parser.add_argument("--levels", type=float, nargs="+", default=list(SENS_LEVELS),
                        help="commuter arrivals per hour for the sensitivity analysis")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2 to compute a confidence interval")

    {"pilot": pilot, "baseline": baseline,
     "alternatives": alternatives, "sensitivity": sensitivity}[args.mode](args)


if __name__ == "__main__":
    main()