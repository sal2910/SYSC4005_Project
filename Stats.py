"""Output analysis: CIs, replication-count planning, paired comparisons."""
import math

import numpy as np
import pandas as pd
from scipy import stats as st

# Principal KPIs: one wait, one service outcome, one utilization, one financial
KPIS = ["ci_coach_wait", "pct_missed", "ci_util_all", "profit"]

# KPIs measured in percentage points. A relative target breaks down when the
# mean is near zero, so these use an absolute half-width target instead.
ABS_TARGETS = {"pct_missed": 1.0}


def ci95(x):
    """
    95% confidence interval for the mean of independent replications.

    :param x: One value per replication
    :return: (mean, sample standard deviation, half-width)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)

    if n < 2:
        return float(x.mean()), float("nan"), float("nan")

    mean = x.mean()
    sd = x.std(ddof=1)
    half_width = st.t.ppf(0.975, n - 1) * sd / math.sqrt(n)

    return float(mean), float(sd), float(half_width)


def summarize(df, cols=KPIS):
    """Returns mean, SD, and 95% CI for each column in a replication DataFrame."""
    rows = []

    for col in cols:
        mean, sd, hw = ci95(df[col])
        rows.append({
            "kpi": col,
            "mean": mean,
            "sd": sd,
            "half_width": hw,
            "ci_low": mean - hw,
            "ci_high": mean + hw,
        })

    return pd.DataFrame(rows);

def reps_needed(df, rel_prec=0.05, cols=KPIS, abs_targets=ABS_TARGETS):
    """
    Estimates how many replications are needed from a pilot run.

    The target half-width is rel_prec (e.g. 5%) of the mean, except for KPIs
    listed in abs_targets (percentage measures), which use a fixed half-width.
    Uses n >= (t * s / target)^2 with the pilot's t value, so treat the
    result as a guide and check the half-widths again after the final run.
    The answer is never below the pilot size.
    """
    n_pilot = len(df)
    rows = []

    for col in cols:
        mean, sd, hw = ci95(df[col])

        if col in abs_targets:
            target = abs_targets[col]
        else:
            target = rel_prec * abs(mean)

        if math.isnan(sd) or target <= 0:
            needed = float("nan")       
        elif sd == 0:
            needed = n_pilot            
        else:
            t = st.t.ppf(0.975, n_pilot - 1)
            needed = max(n_pilot, math.ceil((t * sd / target) ** 2))

        rows.append({
            "kpi": col,
            "pilot_mean": mean,
            "pilot_half_width": hw,
            "target_half_width": target,
            "reps_needed": needed,
        })

    return pd.DataFrame(rows)

def paired_diff(base, alt, cols=KPIS):
    """
    Paired comparison of an alternative against the baseline.

    Replications are matched by their 'rep' number, so both DataFrames must
    come from the same master seed. They are sorted by rep first so a sorted
    or filtered DataFrame cannot silently pair the wrong runs.
    :return: mean (alt - base) with a 95% CI and whether the CI excludes zero
    """
    base = base.sort_values("rep").reset_index(drop=True)
    alt = alt.sort_values("rep").reset_index(drop=True)

    if not base["rep"].equals(alt["rep"]):
        raise ValueError("Baseline and alternative must have the same replications.")

    rows = []

    for col in cols:
        diff = alt[col].to_numpy() - base[col].to_numpy()
        mean, sd, hw = ci95(diff)

        # With fewer than 2 replications hw is NaN, which is never "significant"
        significant = (not math.isnan(hw)) and not (mean - hw <= 0 <= mean + hw)

        rows.append({
            "kpi": col,
            "mean_diff": mean,
            "ci_low": mean - hw,
            "ci_high": mean + hw,
            "significant": significant,
        })

    return pd.DataFrame(rows)