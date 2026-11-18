"""Discrete-event simulation of passenger processing at SFMA.

Flow:  arrival -> check-in (business / coach pool) -> security (business / coach pool) -> gate
       provincial: catches flight if security done at or before departure, else misses
       commuter:   joins FIFO gate queue, boards next commuter flight with a free seat

Event-ordering rule for simultaneous events (smaller number runs first):
    0 security completion, 1 check-in completion, 2 flight departure, 3 arrival.
  -> A passenger who finishes security at exactly the departure time catches the flight
     ("at or before departure"), and servers are freed before new arrivals look for one.
  Remaining ties are broken by insertion order (FIFO) using a sequence counter.

Random numbers: every passenger's bags and service times are drawn when the passenger is
created, from their own streams. Creation order does not depend on the number of servers,
so the same seed gives the same passengers in every alternative (common random numbers).
"""

import heapq, itertools
from collections import deque       # allows for quick front end removal for FIFO
from dataclasses import dataclass
from Rng import make_streams, trunc_norm
import numpy as np

# Event priorities (lower = handled first when times are equal)
SEC_DONE, CI_DONE, DEPART, ARRIVE = 0, 1, 2, 3

# Passenger Class
@dataclass
class Pax:
    """ Passenger Class"""


class Pool:
    """A pool of identical servers with one FIFO queue and time-weighted statistics."""


# Airport Sim Class
class AirportSim:
    """Simulation class"""