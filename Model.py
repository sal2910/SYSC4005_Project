"""Discrete-event simulation of passenger processing at SFMA.

Flow:  arrival -> check-in (business / coach pool) -> security (business / coach pool) -> gate
       provincial: catches flight if security done at or before departure, else misses
       commuter:   joins FIFO gate queue, boards next commuter flight with a free seat

Event-ordering rule for simultaneous events (smaller number runs first):
    0 security completion, 1 check-in completion, 2 provincial departure,
    3 commuter departure, 4 arrival.
  -> A passenger who finishes security at exactly the departure time catches the flight
     ("at or before departure"), and servers are freed before new arrivals look for one.
  Remaining ties are broken by creation order (FIFO) using a sequence counter.

Random numbers: all passengers are generated up front, in bulk, before the clock starts.
Bags and service times therefore never depend on staffing, so the same seed gives the same
passengers in every alternative (common random numbers). Commuters and provincial passengers
draw from separate child streams, so changing the commuter rate does not reshuffle the
provincial passengers (and vice versa).

Speed (compared with drawing one passenger at a time):
    * random variates are drawn as numpy arrays, not one scalar call at a time
    * exogenous events (arrivals, departures) are sorted once and read by index;
      the heap only holds service completions (at most one per busy server)
    * a Pool starts a passenger directly on arrival or release instead of looping
      "try to start" calls, and keeps running sums instead of lists of waits
    * Pax uses __slots__, and the event loop dispatches on an integer code
"""

import heapq
import math
from collections import deque   # allows for quick front end removal for FIFO
from dataclasses import dataclass
from itertools import count

import numpy as np
from scipy.special import ndtr, ndtri

from Rng import make_streams

# Event codes. They double as priorities: lower = handled first when times are equal.
# Security completion happens before departure so finishing exactly
# at departure time still allows the passenger to catch the flight.
# The codes also index EVENT_NAMES and the handler tuple in run_events(): if you reorder
# them, reorder those two as well.
SEC_DONE, CI_DONE, DEPART_PROV, DEPART_COMM, ARRIVE = range(5)
EVENT_NAMES = ("sec_done", "ci_done", "depart_prov", "depart_comm", "arrive")


# ----------------------------------------------------------------------------------------
# Passengers and demand
# ----------------------------------------------------------------------------------------
@dataclass(slots=True)
class Pax:
    """
    Stores passenger information and the outcome of their airport visit.
    kind: "comm" or "prov"
    cls: "biz" or "coach"  (commuters are always "coach")

    Bags and service times are generated when the passenger is created.
    dep and early are only used for provincial passengers.
    t_queue is the time the passenger joined their current queue.
    outcome: "caught" / "missed" (provincial), "boarded" (commuter), "" (still in system)
    """

    kind: str
    cls: str
    t_arr: float
    bags: int
    ci_time: float
    sec_time: float
    dep: float = 0.0
    early: float = 0.0
    t_gate: float = 0.0
    t_queue: float = 0.0
    outcome: str = ""
    pid: int = -1


@dataclass
class Demand:
    """Everything that is fixed before the clock starts: passengers and flight schedules."""

    pax: list
    comm_deps: list     # commuter departure times
    prov_deps: list     # provincial departure times


def trunc_norm_array(rng, mu, sd, lo, hi, size):
    """
    Vectorised version of Rng.trunc_norm: `size` draws from Normal(mu, sd) restricted to
    [lo, hi] by inverse transform, X = mu + sd * F^-1(F(a) + (F(b) - F(a)) * U).
    Given the same uniforms it returns the same values as the scalar function.
    """
    a = ndtr((lo - mu) / sd)
    b = ndtr((hi - mu) / sd)
    x = mu + sd * ndtri(a + (b - a) * rng.random(size))
    return np.clip(x, lo, hi)       # guards against rounding at the limits


# ----------------------------------------------------------------------------------------
# Server pool
# ----------------------------------------------------------------------------------------
class Pool:
    """
    A pool of identical servers with one FIFO queue and time-weighted statistics.

    Invariant: a server is idle only if the queue is empty. arrive() and release() both
    preserve it, so a passenger starts immediately whenever a server is free.
    """

    __slots__ = ("n", "busy", "queue", "wait_sum", "wait_n", "max_q",
                 "area_q", "area_busy", "last")

    def __init__(self, n):
        self.n = n
        self.busy = 0
        self.queue = deque()

        self.wait_sum = 0.0     # total waiting time of passengers who started service
        self.wait_n = 0         # number of service starts
        self.max_q = 0

        # Areas under the queue-length and busy-server curves.
        self.area_q = 0.0
        self.area_busy = 0.0
        self.last = 0.0

    def arrive(self, pax, t):
        """
        Passenger asks for service.
        :return: True if a server was free (service starts now, wait = 0),
                 False if the passenger joined the queue.
        """
        dt = t - self.last
        self.area_q += len(self.queue) * dt
        self.area_busy += self.busy * dt
        self.last = t

        if self.busy < self.n:
            self.busy += 1
            self.wait_n += 1            # started with a wait of zero
            return True

        pax.t_queue = t
        self.queue.append(pax)
        if len(self.queue) > self.max_q:    # only people who really wait count
            self.max_q = len(self.queue)
        return False

    def release(self, t):
        """
        A service finished. The freed server immediately takes the next waiting passenger.
        :return: the passenger who just started service, or None if the queue is empty
        """
        assert self.busy > 0, "Cannot release a server that is not busy."

        dt = t - self.last
        self.area_q += len(self.queue) * dt
        self.area_busy += self.busy * dt
        self.last = t

        if self.queue:
            pax = self.queue.popleft()      # server stays busy with the next passenger
            self.wait_sum += t - pax.t_queue
            self.wait_n += 1
            return pax

        self.busy -= 1
        return None

    def close(self, horizon):
        """Includes the time from the last state change to the simulation horizon."""
        dt = horizon - self.last
        assert dt >= 0, "Pool time cannot move backwards."
        self.area_q += len(self.queue) * dt
        self.area_busy += self.busy * dt
        self.last = horizon

    def in_system(self):
        """Returns the number waiting plus the number in service."""
        return len(self.queue) + self.busy

    def summary(self, horizon):
        """
        Returns this pool's replication-level statistics.
        Waiting times include only passengers who started service.
        'served' is the number of service starts, not service completions.
        """
        return {
            "wait": self.wait_sum / self.wait_n if self.wait_n else 0.0,
            "mean_q": self.area_q / horizon,
            "max_q": self.max_q,
            "util": self.area_busy / (self.n * horizon) if self.n else 0.0,
            "served": self.wait_n,
            "still_queued": len(self.queue),
            "in_service": self.busy,
        }


# ----------------------------------------------------------------------------------------
# Input validation
# ----------------------------------------------------------------------------------------
def validate_config(c):
    """
    Checks the main input restrictions.

    Zero demand and zero servers are allowed for extreme-condition tests.
    The check-in counter limit comes from the configuration, allowing
    verification tests to raise it above the normal six-counter limit.
    """
    if c.horizon <= 0:
        raise ValueError("The simulation horizon must be positive.")
    if c.comm_rate < 0:
        raise ValueError("Commuter demand cannot be negative.")
    if c.comm_every <= 0 or c.prov_every <= 0:
        raise ValueError("Flight intervals must be positive.")
    if c.comm_offset < 0:
        raise ValueError("The first commuter departure cannot be negative.")

    counts = (c.ci_business, c.ci_coach, c.sec_business, c.sec_coach,
              c.comm_cap, c.prov_seats_business, c.prov_seats_coach)
    if any(int(n) != n or n < 0 for n in counts):
        raise ValueError("Server and seat counts must be nonnegative integers.")

    # Read the limit directly so a missing or mistyped field is not hidden.
    max_counters = c.max_checkin_counters
    if int(max_counters) != max_counters or max_counters < 0:
        raise ValueError("max_checkin_counters must be a nonnegative integer.")
    if c.ci_business + c.ci_coach > max_counters:
        raise ValueError(f"Total check-in staffing exceeds the configured "
                         f"limit of {max_counters} counters.")

    if c.arrival_variance <= 0:
        raise ValueError("Arrival variance must be positive.")
    # Prevent provincial arrivals before time zero.
    if not 0 <= c.arrival_low < c.arrival_high <= c.prov_every:
        raise ValueError("Arrival limits must satisfy "
                         "0 <= arrival_low < arrival_high <= prov_every.")

    for probability in (c.prob_occ_business, c.prob_occ_coach, c.ci_prob_other):
        if not 0 <= probability <= 1:
            raise ValueError("Probabilities must be between zero and one.")

    for probabilities in (c.bags_comm, c.bags_prov):
        if (len(probabilities) != 3 or any(p < 0 for p in probabilities)
                or not np.isclose(sum(probabilities), 1.0, rtol=0.0, atol=1e-10)):
            raise ValueError("Bag probabilities must contain three nonnegative "
                             "values that sum to one.")

    if any(m <= 0 for m in (c.ci_mean_pass, c.ci_mean_bag, c.ci_mean_other, c.sec_mean)):
        raise ValueError("Service-time means must be positive.")


# ----------------------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------------------
class AirportSim:
    """
    Simulation class. One object = one replication.
    res = AirportSim(cfg, streams).run()

    run() generates the passengers itself. For hand-calculated tests, pass a scripted
    Demand instead: AirportSim(cfg, streams).run(demand=Demand(...)).
    """

    def __init__(self, cfg, streams, trace=False):
        validate_config(cfg)
        self.cfg = cfg
        self.rng = streams
        self.has_run = False

        # Optional event trace: list of (time, event name, passenger id / flight time)
        self.trace = [] if trace else None

        self.seq = count()      # unique number per event; breaks remaining ties
        self.exo = []           # arrivals and departures, sorted once, read by index
        self.exo_pos = 0
        self.heap = []          # service completions only (one per busy server)

        self.pax = []
        self.flights = {}       # provincial departure time -> passengers booked on it

        self.gate = deque()
        self.gate_marked = 0    # how many passengers at the front were already counted as left behind
        self.gate_wait_sum = 0.0

        self.arrived = 0
        self.prov_done_sec = 0
        self.comm_boarded = 0
        self.comm_left_behind = 0
        self.n_comm_flights = 0
        self.n_prov_flights = 0

        self.ci = {"biz": Pool(cfg.ci_business), "coach": Pool(cfg.ci_coach)}
        self.sec = {"biz": Pool(cfg.sec_business), "coach": Pool(cfg.sec_coach)}
        self.pools = (self.ci["biz"], self.ci["coach"], self.sec["biz"], self.sec["coach"])

    # ------------------------------------------------------------------ demand generation
    def generate_demand(self):
        """
        Draws every passenger and flight for the horizon.

        Commuter interarrival times are exponential (a Poisson process).
        Provincial bookings are binomial per flight, with truncated-normal arrival
        lead times generated independently for each passenger.
        """
        c = self.cfg

        # Separate child streams per passenger type (see module docstring).
        kids = {name: self.rng[name].spawn(2) for name in ("bags", "checkin", "security")}
        comm_rngs = tuple(kids[n][0] for n in ("bags", "checkin", "security"))
        prov_rngs = tuple(kids[n][1] for n in ("bags", "checkin", "security"))

        # Scheduled flights operate even if no passengers are waiting.
        if c.comm_offset > c.horizon:
            n_comm_flights = 0
        else:
            n_comm_flights = int(math.floor((c.horizon - c.comm_offset) / c.comm_every + 1e-9)) + 1
        comm_deps = (c.comm_offset + c.comm_every * np.arange(n_comm_flights)).tolist()

        # At baseline, start with the 6 AM flight.
        # A flight at time zero would require arrivals before the empty start.
        n_prov_flights = int(math.floor(c.horizon / c.prov_every + 1e-9))
        prov_deps = (c.prov_every * np.arange(1, n_prov_flights + 1)).tolist()

        pax = self._commuters(comm_rngs) + self._provincials(prov_rngs, prov_deps)
        return Demand(pax, comm_deps, prov_deps)

    def _draw_service(self, n, bag_probs, rngs):
        """
        Draws the number of bags and the check-in / security times for n passengers.

        Check-in time = boarding pass + one exponential per bag + (with probability
        ci_prob_other) an 'other delay'. All components are independent. Two bag draws
        are always taken per passenger and only the first `bags` of them are used, so the
        amount of randomness consumed does not depend on the realised bag counts.
        """
        c = self.cfg
        bag_rng, ci_rng, sec_rng = rngs

        bags = bag_rng.choice(3, size=n, p=bag_probs)

        ci = ci_rng.exponential(c.ci_mean_pass, n)
        per_bag = ci_rng.exponential(c.ci_mean_bag, (n, 2))
        ci += per_bag[:, 0] * (bags >= 1) + per_bag[:, 1] * (bags >= 2)

        # Draw both values even if the other-delay component does not apply.
        # The baseline probability is 1, so everyone receives this component.
        has_delay = ci_rng.random(n) < c.ci_prob_other
        ci += ci_rng.exponential(c.ci_mean_other, n) * has_delay

        sec = sec_rng.exponential(c.sec_mean, n)
        return bags.tolist(), ci.tolist(), sec.tolist()

    def _commuter_times(self):
        """Poisson arrival times in (0, horizon]: cumulative sums of exponential gaps."""
        c = self.cfg
        if c.comm_rate <= 0:
            return np.empty(0)

        r = self.rng["commuter"]
        mean_gap = 60.0 / c.comm_rate
        expected = c.horizon / mean_gap
        chunk = int(expected + 6.0 * math.sqrt(expected)) + 16  # almost always enough

        t = np.cumsum(r.exponential(mean_gap, chunk))
        while t[-1] <= c.horizon:       # rare: extend the stream
            t = np.concatenate((t, t[-1] + np.cumsum(r.exponential(mean_gap, chunk))))

        return t[: np.searchsorted(t, c.horizon, side="right")]

    def _commuters(self, rngs):
        times = self._commuter_times()
        bags, ci, sec = self._draw_service(len(times), self.cfg.bags_comm, rngs)

        return [Pax("comm", "coach", t, b, x, s)
                for t, b, x, s in zip(times.tolist(), bags, ci, sec)]

    def _provincials(self, rngs, prov_deps):
        c = self.cfg
        r = self.rng["provincial"]
        deps = np.asarray(prov_deps, dtype=float)

        # Occupied seats per flight. Business and coach are independent binomials.
        n_biz = r.binomial(c.prov_seats_business, c.prob_occ_business, len(deps))
        n_coach = r.binomial(c.prov_seats_coach, c.prob_occ_coach, len(deps))

        dep = np.concatenate((np.repeat(deps, n_biz), np.repeat(deps, n_coach)))
        cls = ["biz"] * int(n_biz.sum()) + ["coach"] * int(n_coach.sum())
        n = len(dep)

        # The input gives variance, so take its square root for the SD.
        early = trunc_norm_array(r, c.arrival_mean, math.sqrt(c.arrival_variance),
                                 c.arrival_low, c.arrival_high, n)
        bags, ci, sec = self._draw_service(n, c.bags_prov, rngs)

        return [Pax("prov", k, d - e, b, x, s, d, e)
                for k, d, e, b, x, s in zip(cls, dep.tolist(), early.tolist(), bags, ci, sec)]

    # ------------------------------------------------------------------ event machinery
    def load(self, demand):
        """Registers the passengers and builds the sorted list of exogenous events."""
        seq = self.seq
        exo = []

        for i, p in enumerate(demand.pax):
            p.pid = i
            exo.append((p.t_arr, ARRIVE, next(seq), p))
            if p.kind == "prov":
                self.flights.setdefault(p.dep, []).append(p)

        for t in demand.prov_deps:
            self.flights.setdefault(t, [])
            exo.append((t, DEPART_PROV, next(seq), t))

        for t in demand.comm_deps:
            exo.append((t, DEPART_COMM, next(seq), None))

        # The unique sequence number is compared before the data, so passengers are
        # never compared with each other.
        exo.sort()
        self.exo = exo
        self.pax = demand.pax

    def _start_ci(self, p, t):
        heapq.heappush(self.heap, (t + p.ci_time, CI_DONE, next(self.seq), p))

    def _start_sec(self, p, t):
        heapq.heappush(self.heap, (t + p.sec_time, SEC_DONE, next(self.seq), p))

    def on_arrive(self, p, t):
        """Sends an arriving passenger to the appropriate check-in queue."""
        self.arrived += 1

        if self.ci[p.cls].arrive(p, t):
            self._start_ci(p, t)

    def on_ci_done(self, p, t):
        """Frees the check-in counter, then sends the passenger to the security queue."""
        nxt = self.ci[p.cls].release(t)
        if nxt is not None:
            self._start_ci(nxt, t)

        if self.sec[p.cls].arrive(p, t):
            self._start_sec(p, t)

    def on_sec_done(self, p, t):
        """
        Frees the security resource, then finishes the passenger's processing.

        Provincial: caught unless the departure event already marked them as missed.
        Because security completion is handled before departure at equal times,
        finishing exactly at departure still counts as catching the flight.
        Commuter: joins the FIFO gate queue.
        """
        nxt = self.sec[p.cls].release(t)
        if nxt is not None:
            self._start_sec(nxt, t)

        if p.kind == "prov":
            self.prov_done_sec += 1
            if not p.outcome:
                p.outcome = "caught"
        else:
            p.t_gate = t
            self.gate.append(p)

    def on_depart_prov(self, dep, t):
        """Records a provincial departure and marks missed passengers."""
        self.n_prov_flights += 1

        # Anyone who has not finished security misses the flight.
        # Assumption: they remain in processing until they finish.
        for p in self.flights[dep]:
            if not p.outcome:
                p.outcome = "missed"

    def on_depart_comm(self, unused, t):
        """
        Boards commuters in FIFO order until the flight is full.

        Each passenger is counted as left behind at most once, even if
        more than one full flight departs before they eventually board.
        Passengers already counted are always at the front of the gate queue
        (new arrivals join at the back), so only a count needs to be tracked.
        """
        self.n_comm_flights += 1
        gate = self.gate
        k = min(len(gate), self.cfg.comm_cap)

        for _ in range(k):
            p = gate.popleft()
            p.outcome = "boarded"
            self.gate_wait_sum += t - p.t_gate
        self.comm_boarded += k

        remaining = len(gate)
        already_counted = max(0, self.gate_marked - k)
        self.comm_left_behind += remaining - already_counted
        self.gate_marked = remaining

    def run_events(self):
        """
        Main loop. Takes whichever comes first of the next exogenous event and the next
        service completion. Their (time, code, sequence) tuples compare directly.
        Events at the horizon are included; later events are not processed.
        """
        horizon = self.cfg.horizon
        exo, heap = self.exo, self.heap
        n_exo = len(exo)
        i = 0

        handlers = (self.on_sec_done, self.on_ci_done, self.on_depart_prov,
                    self.on_depart_comm, self.on_arrive)
        if self.trace is not None:
            handlers = tuple(self._traced(h, name) for h, name in zip(handlers, EVENT_NAMES))

        while True:
            if i < n_exo and (not heap or exo[i] < heap[0]):
                ev, from_exo = exo[i], True
            elif heap:
                ev, from_exo = heap[0], False
            else:
                break

            t = ev[0]
            if t > horizon:
                break

            if from_exo:
                i += 1
            else:
                heapq.heappop(heap)

            handlers[ev[1]](ev[3], t)

        self.exo_pos = i

    def _traced(self, handler, name):
        """Wraps a handler so each event it handles is appended to self.trace."""
        def wrapper(data, t):
            self.trace.append((t, name, data.pid if isinstance(data, Pax) else data))
            handler(data, t)
        return wrapper

    # ------------------------------------------------------------------ checks and results
    def in_ci(self):
        """Returns the total number waiting or in service at check-in."""
        return self.ci["biz"].in_system() + self.ci["coach"].in_system()

    def in_sec(self):
        """Returns the total number waiting or in service at security."""
        return self.sec["biz"].in_system() + self.sec["coach"].in_system()

    def check(self):
        """
        Checks resource-state consistency and passenger conservation.

        Everyone who arrived must be at check-in, security, the commuter
        gate, or have left the modeled processing system.
        Provincial passengers leave the tracked system after security.
        """
        horizon = self.cfg.horizon

        for pool in self.pools:
            assert 0 <= pool.busy <= pool.n, "Busy-server count is outside the pool capacity."
            assert pool.busy == pool.n or not pool.queue, "A server is idle while people wait."

        # Every busy server has exactly one pending completion event.
        assert len(self.heap) == sum(pool.busy for pool in self.pools), (
            "Pending completions do not match busy servers.")

        not_yet_arrived = sum(1 for e in self.exo[self.exo_pos:] if e[1] == ARRIVE)
        assert self.arrived + not_yet_arrived == len(self.pax), (
            "Some generated passengers are unaccounted for.")

        inside = self.in_ci() + self.in_sec() + len(self.gate)
        left = self.comm_boarded + self.prov_done_sec

        assert self.arrived == inside + left, (
            f"Passenger count mismatch: {self.arrived} arrived, {inside} inside, {left} left.")

        for p in self.pax:
            if p.kind == "prov" and p.dep <= horizon:
                assert p.outcome in ("caught", "missed"), (
                    "A provincial passenger has no flight outcome.")

    def run(self, demand=None, check=True):
        """
        Runs one replication and returns its performance measures.

        :param demand: scripted Demand for tests; generated from the random streams if None
        :param check: run the consistency assertions at the end
        """
        if self.has_run:
            raise RuntimeError("Create a new AirportSim object for each replication.")
        self.has_run = True

        self.load(demand if demand is not None else self.generate_demand())
        self.run_events()

        for pool in self.pools:
            pool.close(self.cfg.horizon)

        if check:
            self.check()
        return self.results()

    def provincial_fare(self, p):
        """Returns the provincial fare for the passenger's cabin."""
        return self.cfg.fare_business if p.cls == "biz" else self.cfg.fare_prov_coach

    def results(self):
        """
        Collects station statistics, flight outcomes, and financial results.

        Mean station waits include only passengers who started service.
        Remaining queues are reported separately.
        Commuter gate waits include only passengers who boarded.
        """
        c = self.cfg
        out = {}

        for stage, pools in (("ci", self.ci), ("sec", self.sec)):
            total_wait = busy_area = 0.0
            total_started = servers = queued = in_service = 0

            for cls in ("biz", "coach"):
                pool = pools[cls]

                for name, value in pool.summary(c.horizon).items():
                    out[f"{stage}_{cls}_{name}"] = value

                total_wait += pool.wait_sum
                total_started += pool.wait_n
                busy_area += pool.area_busy
                servers += pool.n
                queued += len(pool.queue)
                in_service += pool.busy

            out[f"{stage}_wait_all"] = total_wait / total_started if total_started else 0.0

            # Combine busy-server time across both cabins.
            # This weights utilization by the number of available servers.
            out[f"{stage}_util_all"] = busy_area / (servers * c.horizon) if servers else 0.0
            out[f"{stage}_still_queued"] = queued
            out[f"{stage}_in_service"] = in_service

        # One pass over the passengers for flight outcomes and ticket revenue.
        prov_total = comm_total = missed = refunded = 0
        prov_revenue = refund_value = 0.0

        for p in self.pax:
            if p.kind == "comm":
                comm_total += 1
                continue

            fare = self.provincial_fare(p)
            prov_total += 1
            prov_revenue += fare

            if p.outcome == "missed":
                missed += 1
                if p.early >= c.prov_refund_min:
                    refunded += 1
                    refund_value += fare

        out["prov_total"] = prov_total

        # With no provincial passengers, these percentages are stored as zero.
        # Treat them as not applicable when interpreting a zero-demand test.
        out["pct_missed"] = 100.0 * missed / prov_total if prov_total else 0.0
        out["pct_caught"] = 100.0 * (prov_total - missed) / prov_total if prov_total else 0.0
        out["refund_count"] = refunded
        out["refund_value"] = refund_value

        out["comm_total"] = comm_total
        out["comm_boarded"] = self.comm_boarded
        out["comm_gate_wait"] = (self.gate_wait_sum / self.comm_boarded
                                 if self.comm_boarded else 0.0)
        out["comm_left_behind"] = self.comm_left_behind
        out["comm_still_at_gate"] = len(self.gate)

        # Provincial revenue is collected for reserved seats.
        # Assumption: commuter revenue is collected only when passengers board.
        # Refunds are deducted separately in the profit calculation.
        ticket_revenue = prov_revenue + self.comm_boarded * c.fare_comm_coach

        flight_cost = (self.n_prov_flights * c.prov_operating_cost
                       + self.n_comm_flights * c.comm_operating_cost)

        # Check-in agents are paid for the full simulation horizon.
        # Divide by 60 to convert minutes to hours.
        staff_cost = (c.ci_business + c.ci_coach) * c.agent_wage * c.horizon / 60.0

        if ticket_revenue > 0:
            staff_ratio = staff_cost / ticket_revenue
        elif staff_cost > 0:
            staff_ratio = float("inf")
        else:
            staff_ratio = 0.0

        out["comm_flights"] = self.n_comm_flights
        out["prov_flights"] = self.n_prov_flights
        out["ticket_revenue"] = ticket_revenue
        out["flight_cost"] = flight_cost
        out["staff_cost"] = staff_cost
        out["staff_ratio"] = staff_ratio

        # Compare directly so zero revenue is handled correctly.
        out["staff_ok"] = int(staff_cost <= c.staff_limit * ticket_revenue)
        out["profit"] = ticket_revenue - refund_value - flight_cost - staff_cost

        return out


def run_one(cfg, seed_seq):
    """
    Runs one independent replication.

    :param cfg: Simulation configuration
    :param seed_seq: Child SeedSequence assigned to this replication
    :return: Dictionary of replication-level performance measures
    """
    return AirportSim(cfg, make_streams(seed_seq)).run()