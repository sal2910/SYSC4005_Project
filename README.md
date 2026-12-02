# SFMA Passenger-Processing Simulation

SYSC 4005 – Discrete Simulation/Modeling, Fall 2026 – Course Project

Discrete-event simulation of passenger processing at Smiths Falls / Montague Airport (SFMA):
check-in, security screening, and boarding for one commuter service (Ottawa) and one provincial
service (Calgary). The code runs independent replications, computes 95% confidence intervals, and
compares check-in staffing policies and demand levels.

All times are in **minutes**. The simulated horizon is 7 days (10,080 minutes), starting empty.

## 1. Requirements

- Python **3.10 or later** (the model uses `@dataclass(slots=True)`)
- numpy **1.25 or later** (the model uses `Generator.spawn`)
- pandas, scipy

Versions used to produce the reported results: Python 3.12.3, numpy 2.5.4, pandas 3.0.6,
scipy 1.18.1. NumPy does not guarantee identical random streams across versions, so use these
versions if you want to match the CSV files digit for digit (see section 6).

```
pip install -r requirements.txt
```

`requirements.txt`:

```
numpy>=1.25
pandas
scipy
```

## 2. Project files

| File | Purpose |
|---|---|
| `config.py` | All input parameters (frozen `Config` dataclass). |
| `Model.py` | The simulator: passengers, server pools, event loop, results. |
| `Rng.py` | Seeding (`make_streams`) and the truncated-normal generator. |
| `Stats.py` | Confidence intervals, replication planning, paired comparisons, principal KPIs. |
| `experiments.py` | Command-line driver for the pilot, baseline, alternatives and sensitivity experiments. |
| `test_model.py` | Verification and credibility tests. |
| `results/` | Created by `experiments.py`: replication-level and summary CSV files. |

### Main parts of `Model.py`

- `Pax`: one passenger and their outcome.
- `Pool`: identical servers with one FIFO queue and time-weighted statistics.
- `AirportSim`: one replication. `generate_demand()` draws all passengers and flights;
  `load()` builds the event list; `run_events()` is the event loop; `on_arrive`, `on_ci_done`,
  `on_sec_done`, `on_depart_prov`, `on_depart_comm` are the event handlers; `check()` runs
  consistency assertions; `results()` computes all measures.
- `run_one(cfg, seed_seq)`: runs one replication and returns a dictionary of measures.

## 3. Quick start

```
python -m unittest test_model        # tests (about 4 seconds)
python experiments.py                # all experiments (about 25 seconds on one core)
```

With no arguments, `experiments.py` runs everything: a 10-replication pilot, then the baseline,
the check-in alternatives and the demand sensitivity analysis, with 30 replications each.

## 4. Running the experiments

```
python experiments.py <mode> [--n N] [--seed SEED] [--workers W] [--levels L1 L2 ...]
```

| Mode | What it does | Files written to `results/` |
|---|---|---|
| `pilot` | Baseline, 10 replications by default (`--n`). Prints the principal KPIs with 95% CIs and the number of replications needed for the precision target. | `pilot.csv` |
| `baseline` | Baseline system. Prints principal KPIs with 95% CIs and all required measures. | `baseline.csv`, `baseline_summary.csv` |
| `alternatives` | Five check-in staffing policies on identical seeds. Prints KPI tables and paired differences against the baseline. | `alternatives.csv`, `alternatives_paired.csv` |
| `sensitivity` | The same five policies at three commuter arrival rates (default 30, 40, 50 per hour). | `sensitivity.csv`, `sensitivity_paired.csv` |
| `all` (default) | Pilot with 10 replications, then the other three modes. | all of the above |

| Option | Meaning | Default |
|---|---|---|
| `--n` | Replications per configuration | 30 |
| `--seed` | Master seed | 4005 |
| `--workers` | Worker processes. Results are identical for any value. This only speeds things up on multi-core machines. | 1 |
| `--levels` | Commuter arrivals per hour for `sensitivity`, for example `--levels 25 40 55` | 30 40 50 |

Examples:

```
python experiments.py pilot --n 10
python experiments.py baseline --n 30
python experiments.py alternatives --n 30
python experiments.py sensitivity --n 30 --levels 30 40 50
```

### Experiment design

- **Decision area (section 8.2):** how up to six check-in counters are split between business and
  coach passengers. Policies (business + coach counters): 1B+3C (baseline), 1B+4C, 1B+5C, 2B+3C,
  2B+4C. Security staffing stays at its baseline. Edit `POLICIES` in `experiments.py` to change them.
- **Sensitivity factor (section 8.4):** commuter arrival rate, at 30 (low), 40 (baseline) and
  50 (high) passengers per hour, with every policy rerun at each level. Edit `SENS_LEVELS` or use
  `--levels`.
- **Principal KPIs** (defined in `Stats.py`): mean coach check-in wait (`ci_coach_wait`),
  percentage of provincial passengers who miss their flight (`pct_missed`), overall check-in
  utilisation (`ci_util_all`), and profit (`profit`).
- **Comparisons** are paired by replication: every policy and demand level uses the same
  replication seeds (common random numbers), so each alternative faces the same passengers.
- **Replication count:** the pilot reports the replications needed for a half-width of 5% of the
  mean (1 percentage point for `pct_missed`). The same `--n` is then used for every experiment.

## 5. Changing parameters

All inputs are fields of the frozen `Config` dataclass in `config.py`. Do not edit `Model.py` to
run an experiment. Create a modified copy instead:

```python
from dataclasses import replace
from config import Config
from experiments import alt_config, run_config

cfg = replace(Config(), ci_coach=4, comm_rate=50.0)   # any fields can be changed
cfg2 = alt_config(1, 5, comm_rate=50.0)               # check-in counters + any other changes
df = run_config(cfg, n=30)                            # one row per replication
```

Main parameters (defaults in brackets):

| Group | Fields |
|---|---|
| Horizon | `horizon` (10,080 min = 7 days) |
| Commuter service | `comm_rate` (40 per hour), `comm_cap` (40 seats), `comm_every` (60 min), `comm_offset` (30 min) |
| Provincial service | `prov_every` (360 min), `prov_seats_business` (40), `prov_seats_coach` (140), `prob_occ_business` (0.75), `prob_occ_coach` (0.85) |
| Arrival lead time | `arrival_mean` (75), `arrival_variance` (50), `arrival_low` (45), `arrival_high` (105) |
| Refunds | `prov_refund_min` (90 min) |
| Baggage | `bags_comm` (0.70, 0.25, 0.05), `bags_prov` (0.30, 0.50, 0.20) |
| Check-in | `ci_business` (1), `ci_coach` (3), `ci_mean_pass` (2), `ci_mean_bag` (1), `ci_mean_other` (3), `ci_prob_other` (1.0), `max_checkin_counters` (6) |
| Security | `sec_business` (1), `sec_coach` (2), `sec_mean` (3) |
| Money | `fare_business` (1000), `fare_prov_coach` (500), `fare_comm_coach` (200), `prov_operating_cost` (12000), `comm_operating_cost` (1500), `agent_wage` (35 per hour), `staff_limit` (0.05) |

`ci_prob_other` is the probability that a passenger has the "other problems/delays" component of
check-in service. The default of 1.0 is the literal reading of the specification (everyone).

Invalid inputs raise `ValueError` (see `validate_config` in `Model.py`).

## 6. Reproducibility

- **Master seed:** `MASTER_SEED = 4005` in `experiments.py` (override with `--seed`).
- **Replication seeds:** replication `i` uses child `i` of `np.random.SeedSequence(master_seed).spawn(n)`.
  Children are independent, so replications are independent. Spawning is prefix-stable: the first
  10 replications of a 30-replication run are exactly the pilot's 10.
- **Streams within a replication:** `Rng.make_streams` creates separate generators for commuter
  arrivals, provincial bookings, bags, check-in times and security times. `Model.py` splits the
  last three again so commuters and provincial passengers never share a stream.
- **Common random numbers:** passengers (arrival times, bags, service requirements) are all
  generated before the clock starts, so they do not depend on staffing. A policy change therefore
  never changes who arrives or how long they need.
- **Recorded seeds:** every row of every replication-level CSV stores `master_seed` and `rep`, which
  identify the replication seed.
- **Library versions:** the same seed gives the same numbers on the same numpy version. Other
  versions may differ in the last digits, although the statistics agree.

To reproduce every reported table and figure input:

```
pip install -r requirements.txt
python experiments.py
python -m unittest -v test_model 2> results/verification_log.txt
```

## 7. Output files

Replication-level files (`pilot.csv`, `baseline.csv`, `alternatives.csv`, `sensitivity.csv`) have one
row per replication, with `rep` and `master_seed` first, then `policy` and `comm_rate` where they
apply, then the measures:

| Category | Columns |
|---|---|
| Check-in and security, per cabin (`ci_`/`sec_` + `biz`/`coach`) | `_wait` (mean wait, min), `_mean_q`, `_max_q`, `_util`, `_served`, `_still_queued`, `_in_service` |
| Station totals | `ci_wait_all`, `ci_util_all`, `sec_wait_all`, `sec_util_all` |
| Provincial service | `prov_total`, `pct_caught`, `pct_missed`, `refund_count`, `refund_value` |
| Commuter service | `comm_total`, `comm_boarded`, `comm_gate_wait`, `comm_left_behind`, `comm_still_at_gate` |
| Financial | `ticket_revenue`, `flight_cost`, `staff_cost`, `staff_ratio`, `staff_ok`, `profit`, `comm_flights`, `prov_flights` |

Summary files hold the mean, standard deviation and 95% confidence interval of each measure.
`*_paired.csv` files hold the mean paired difference (policy − baseline) with its 95% CI and
whether the interval excludes zero.

## 8. Verification and credibility tests

`python -m unittest -v test_model`. Test classes are named after the report section they support.

| Class | Technique |
|---|---|
| `V1_EventTrace` | Verification: event traces for one or two passengers compared with a hand-derived sequence. |
| `V2_HandCalculated` | Verification: deterministic scenarios with hand-calculated waits, outcomes, refunds and profit. |
| `V3_Conservation` | Verification: passenger conservation and counting identities on the full random model. |
| `C1_QueueingTheory` | Credibility: check-in reduced to an M/M/3 queue and compared with Erlang C and Little's law. |
| `C2_ExpectedBehaviour` | Credibility: waits move in the expected direction when counters, servers or demand change. |

In addition, `AirportSim.check()` runs consistency assertions after every replication.

## 9. Modelling assumptions

- **Passengers:** every passenger travels alone. Commuters are always coach and share the coach
  check-in and security queues with provincial coach passengers.
- **Provincial flights:** at minutes 360, 720, ..., 10,080 (28 flights; the midnight flight at
  time 0 is skipped because its passengers would have to arrive before the simulation starts).
  Occupied business and coach seats are binomial. Arrival lead time is a truncated normal on
  [45, 105] minutes (mean 75, variance 50 before truncation), generated by inverse transform.
- **Commuter flights:** every 60 minutes starting at minute 30 (168 flights). Commuters are not
  tied to a flight. They wait in a FIFO gate queue and board the next flight with a free seat.
  A passenger is counted as "left behind" at most once.
- **Check-in time:** boarding pass + one exponential draw per bag + other delay (with probability
  `ci_prob_other`). All components are independent.
- **Queues:** separate business and coach FIFO queues at check-in and at security.
- **Missed flights:** a provincial passenger who finishes security after departure misses the flight
  and still occupies counters until they finish. A missed passenger who arrived at least 90 minutes
  early is refunded.
- **Event ordering:** security completion, check-in completion, provincial departure, commuter
  departure, arrival (lowest first). A passenger finishing security exactly at departure catches
  the flight. Remaining ties are broken by creation order.
- **Revenue:** provincial tickets count for every reserved seat. Commuter tickets count only when
  the passenger boards. Refunds are subtracted in the profit calculation.
- **Staffing constraint:** check-in staffing cost = (business + coach counters) × wage × horizon in
  hours, with every agent paid for the whole horizon. It is compared with gross ticket revenue
  (before refunds) against the 5% limit (`staff_ok`, `staff_ratio`).
- **Statistics:** waits include only passengers who started service. Queue lengths are time-averaged
  over the horizon. Passengers still queued at the end are reported separately.

## 10. Limitations

- No real SFMA data were provided, so the model is not validated against observed performance.
  The credibility checks show agreement with queueing theory and expected behaviour only.
- Under the specified baseline inputs, coach check-in is saturated (about 100% utilisation), so its
  queue grows through the whole week and the simulation has no steady state. Results describe a
  finite, empty-start week, not long-run averages.
- Commuter arrivals are a stationary Poisson process, and demand is identical across flight times.
- Provincial lead times follow a truncated normal; real arrivals are often skewed.

## 11. Troubleshooting

| Message | Cause and fix |
|---|---|
| `TypeError: dataclass() got an unexpected keyword argument 'slots'` | Python is older than 3.10. Upgrade Python. |
| `AttributeError: 'Generator' object has no attribute 'spawn'` | numpy is older than 1.25. Run `pip install -U numpy`. |
| `ModuleNotFoundError: No module named 'scipy'` | Run `pip install -r requirements.txt`. |
| `ValueError: ... exceeds the configured limit of 6 counters` | Business + coach counters exceed `max_checkin_counters`. |
