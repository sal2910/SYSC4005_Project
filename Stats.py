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