"""Seeding + random-variate helpers.

Seeding procedure: SeedSequence(master_seed).spawn(n_reps) -> one child per replication.
Each replication spawns independent named streams (arrivals, bags, check-in, security) so
that changing e.g. the number of servers does not reshuffle the arrival stream
(this gives common random numbers across alternatives when the same master_seed is used).
"""

from statistics import NormalDist
import numpy as np

STREAMS = ("commuter", "provincial", "bags", "checkin", "security")
ND = NormalDist()       # standard normal (mean = 0, sd =1)

def make_streams(seed) -> dict:
    """
    Creates 4 independent random number generators (RNGs) from a given Numpy seed
    sequence.
    """
    # fresh copy of the original seed sequence
    fresh = np.random.SeedSequence(seed.entropy, spawn_key=seed.spawn_key)
    # makes 4 independent child seeds using spawn(), then turns each into generators
    return {n: np.random.default_rng(s) for n, s in zip(STREAMS, fresh.spawn(len(STREAMS)))}

def trunc_norm(rng, mu, sd, lo, hi):
    """
    Draws one value from a normal(mu, sd) restricted to [lo, hi].
    Inverse-transform: U ~ Unif(F(a), F(b)); X = mu + sigma * F^-1(U).
    :param rng: Random number generator
    :param mu: Mean
    :param sd: Standard deviation
    :param lo: Lower bound
    :param hi: Higher bound
    :return: One value from a truncated normal distribution
    """
    # Standardizes both limits as z = (limit − mu)/sd, then gets their cumulative probabilities.
    # a is the probability below lo and b is the probability below hi.
    a, b = ND.cdf((lo - mu) / sd), ND.cdf((hi - mu) / sd)
    return mu + sd * ND.inv_cdf(a + (b-a) * rng.random())