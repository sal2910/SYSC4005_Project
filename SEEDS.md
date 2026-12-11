# Random-Number Seeds: Record and Generation Procedure

## Summary

All randomness in the simulation comes from one master seed, **4005**. Each replication gets
its own independent seed derived from it. The same 30 replication seeds are reused by every
experiment (pilot, baseline, all policies, all demand levels).

The record of the seeds is `results/seeds.csv` (created by `python record_seeds.py`).
Every replication-level result file also stores `master_seed` and `rep` in each row.

## Procedure

NumPy's `SeedSequence` is used. It derives statistically independent child seeds
deterministically, so no seed is ever typed in by hand except the master seed.

| Level | Seed | Where in the code |
|---|---|---|
| Master | `SeedSequence(4005)` | `MASTER_SEED` in `experiments.py` |
| Replication *i* | child *i* of `SeedSequence(4005).spawn(n)`, i.e. `spawn_key = (i,)` | `run_config()` in `experiments.py` |
| Named stream | child *k* of the replication seed, `spawn_key = (i, k)` | `make_streams()` in `Rng.py` |
| Passenger-type sub-stream | child 0 (commuters) or 1 (provincial) of a named stream, `spawn_key = (i, k, 0)` or `(i, k, 1)` | `generate_demand()` in `Model.py` |

Named streams, in the order `Rng.STREAMS` lists them:

| k | Stream | Used for |
|---|---|---|
| 0 | `commuter` | Commuter arrival times |
| 1 | `provincial` | Provincial seat bookings and arrival lead times |
| 2 | `bags` | Number of checked bags |
| 3 | `checkin` | Check-in service times |
| 4 | `security` | Security service times |

Streams 2, 3 and 4 are each split once more, so commuters and provincial passengers never
share a stream: child `(i, k, 0)` serves commuters and `(i, k, 1)` serves provincial passengers.

## Properties

- **Independent replications.** Children of one `SeedSequence` are designed to be statistically
  independent, so replications do not share random numbers.
- **Reproducible.** The derivation is deterministic: the same master seed always gives the same
  replication seeds.
- **Prefix-stable.** Replication *i* has the same seed whether 10, 30 or 100 replications are run.
  The pilot's 10 replications are exactly the first 10 of the final 30.
- **Common random numbers.** All passengers (arrival times, bags, service times) are generated before
  the clock starts and do not depend on staffing. Every policy and demand level therefore reuses the
  same seeds, and each policy faces the same passengers. Policy comparisons are paired by `rep`.
- **Separate streams.** Changing the commuter rate does not change the provincial passengers, and
  changing staffing changes no random draw.

## The record

`results/seeds.csv` has one row per replication:

| Column | Meaning |
|---|---|
| `rep` | Replication number, 0 to 29 |
| `master_seed` | 4005 |
| `entropy` | Entropy of the replication's `SeedSequence` (equals the master seed) |
| `spawn_key` | Position in the seed tree, `(rep,)` |
| `fingerprint` | Four 32-bit words from `generate_state(4)`: an identifier that changes if the seed differs |
| `numpy_version`, `python_version` | Environment that produced the file |

Worked example, replication 7: `entropy = 4005`, `spawn_key = (7,)`, fingerprint
`e2721a9c-932212b0-ed4af1fa-ece27f7f`. Its named streams are `(7, 0)` to `(7, 4)`.

## Reproducing

One replication:

```python
import numpy as np
from config import Config
from Model import run_one

seed = np.random.SeedSequence(4005, spawn_key=(7,))      # same as SeedSequence(4005).spawn(30)[7]
print(run_one(Config(), seed))
```

All replications of every experiment: `python experiments.py`.

Check the record against the procedure: `python record_seeds.py --check`.

## Caveat

NumPy does not guarantee identical random streams across versions. The seeds are the same in any
version, but the numbers drawn from them can differ in the last digits. The versions used are in
`seeds.csv`. To match the reported values exactly, use the same Python and NumPy versions
(see `requirements.txt` and the README). `Generator.spawn` needs NumPy 1.25 or later.
