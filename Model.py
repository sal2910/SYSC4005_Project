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
# Security completion happens before departure so finishing exactly
# at departure time still allows the passenger to catch the flight.
SEC_DONE, CI_DONE, DEPART, ARRIVE = 0, 1, 2, 3

# Passenger Class
@dataclass
class Pax:
    """ 
    Stores passenger information and the outcome of their airport visit.
    kind: "comm" or "prov"
    cls: "biz" or "coach"

    Bags and service times are generated when the passenger is created.
    dep and early are only used for provincial passengers.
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
    outcome: str = ""
    left_behind: bool = False

class Pool:
    """A pool of identical servers with one FIFO queue and time-weighted statistics."""

    def __init__(self, n):
        self.n = n
        self.busy = 0
        self.queue = deque()

        self.waits = []
        self.max_q = 0

        # Areas under the queue-length and busy-server curves.
        self.area_q = 0.0
        self.area_busy = 0.0
        self.last = 0.0

    def update(self, t):
        """
        Updates the time-weighted statistics before the pool changes state.
        The previous queue length and busy count apply over the elapsed time.
        """
        dt = t - self.last
        assert dt >= 0, "Pool time cannot move backwards."

        self.area_q += len(self.queue) * dt
        self.area_busy += self.busy * dt
        self.last = t

    def join(self, pax, t):
        """
        Adds a passenger to the FIFO queue.
        The queue-entry time is stored to calculate their waiting time.
        """
        self.update(t)
        self.queue.append((pax, t))

    def try_start(self, t):
        """
        Starts the next waiting passenger if a server is free.
        :return: Passenger starting service, or None
        """
        self.update(t)

        if self.busy >= self.n or not self.queue:
            return None

        pax, t_join = self.queue.popleft()
        self.busy += 1
        self.waits.append(t - t_join)

        return pax

    def release(self, t):
        """Releases one server when service finishes."""
        self.update(t)

        assert self.busy > 0, "Cannot release a server that is not busy."
        self.busy -= 1

    def note_queue(self):
        """
        Records the maximum queue after available servers have been filled.
        Someone who starts service immediately should not count as waiting.
        """
        self.max_q = max(self.max_q, len(self.queue))

    def close(self, horizon):
        """Includes the time from the last update to the simulation horizon."""
        self.update(horizon)

    def in_system(self):
        """Returns the number waiting plus the number in service."""
        return len(self.queue) + self.busy

    def summary(self, horizon):
        """
        Returns this pool's replication-level statistics.
        Waiting times include only passengers who started service.
        'served' is the number of service starts, not service completions.
        """
        count = len(self.waits)

        return {
            "wait": sum(self.waits) / count if count else 0.0,
            "mean_q": self.area_q / horizon,
            "max_q": self.max_q,
            "util": (
                self.area_busy / (self.n * horizon)
                if self.n else 0.0
            ),
            "served": count,
            "still_queued": len(self.queue),
            "in_service": self.busy,
        }

# Airport Sim Class
class AirportSim:
    """
    Simulation class. One object = one replication.
    res = AirportSim(cfg, seed).run()
    """
    def __init__(self, cfg, streams):
        self.cfg = cfg
        self.rng = streams
        self.validate_config()

        self.events = []

        # Gives each event a unique number to break remaining ties.
        self.seq = itertools.count()
        self.has_run = False

        self.pax = []
        self.flights = {}

        self.gate = deque()
        self.gate_waits = []

        self.arrived = 0
        self.prov_done_sec = 0
        self.comm_boarded = 0
        self.comm_left_behind = 0

        self.n_comm_flights = 0
        self.n_prov_flights = 0

        self.pools = {
            ("ci", "biz"): Pool(cfg.ci_business),
            ("ci", "coach"): Pool(cfg.ci_coach),
            ("sec", "biz"): Pool(cfg.sec_business),
            ("sec", "coach"): Pool(cfg.sec_coach),
        }

    def validate_config(self):
        """
        Checks the main input restrictions.

        Zero demand and zero servers are allowed for extreme-condition tests.
        The check-in counter limit comes from the configuration, allowing
        verification tests to raise it above the normal six-counter limit.
        """
        c = self.cfg

        if c.horizon <= 0:
            raise ValueError("The simulation horizon must be positive.")

        if c.comm_rate < 0:
            raise ValueError("Commuter demand cannot be negative.")

        if c.comm_every <= 0 or c.prov_every <= 0:
            raise ValueError("Flight intervals must be positive.")

        if c.comm_offset < 0:
            raise ValueError(
                "The first commuter departure cannot be negative."
            )
        counts = (
            c.ci_business,
            c.ci_coach,
            c.sec_business,
            c.sec_coach,
            c.comm_cap,
            c.prov_seats_business,
            c.prov_seats_coach,
        )

        if any(int(n) != n or n < 0 for n in counts):
            raise ValueError(
                "Server and seat counts must be nonnegative integers."
            )

        # Read the limit directly so a missing or mistyped field is not hidden.
        # Verification tests can raise this limit through Config.
        max_counters = c.max_checkin_counters

        if int(max_counters) != max_counters or max_counters < 0:
            raise ValueError(
                "max_checkin_counters must be a nonnegative integer."
            )

        if c.ci_business + c.ci_coach > max_counters:
            raise ValueError(
                f"Total check-in staffing exceeds the configured "
                f"limit of {max_counters} counters."
            )

        if c.arrival_variance <= 0:
            raise ValueError("Arrival variance must be positive.")

         # Prevent provincial arrivals before time zero.
        if not 0 <= c.arrival_low < c.arrival_high <= c.prov_every:
            raise ValueError(
                "Arrival limits must satisfy "
                "0 <= arrival_low < arrival_high <= prov_every."
            )

        for probability in (
            c.prob_occ_business,
            c.prob_occ_coach,
            c.ci_prob_other,
        ):
            if not 0 <= probability <= 1:
                raise ValueError(
                    "Probabilities must be between zero and one."
                )

        for probabilities in (c.bags_comm, c.bags_prov):
            if (
                len(probabilities) != 3
                or any(p < 0 for p in probabilities)
                or not np.isclose(
                    sum(probabilities),
                    1.0,
                    rtol=0.0,
                    atol=1e-10,
                )
            ):
                raise ValueError(
                    "Bag probabilities must contain three nonnegative "
                    "values that sum to one."
                )

        means = (
            c.ci_mean_pass,
            c.ci_mean_bag,
            c.ci_mean_other,
            c.sec_mean,
        )

        if any(mean <= 0 for mean in means):
            raise ValueError("Service-time means must be positive.")

    def schedule(self, t, priority, event, data=None):
        """
        Adds an event to the event list.

        The sequence number breaks ties without comparing passenger objects.
        """
        heapq.heappush(
            self.events,
            (t, priority, next(self.seq), event, data),
        )

    def make_pax(self, kind, cls, t_arr, dep=0.0, early=0.0):
        """
        Creates a passenger and schedules their arrival.
        All service times are drawn here so changing staffing does not change
        the service requirements assigned to the same passengers.
        """
        c = self.cfg
        probabilities = c.bags_comm if kind == "comm" else c.bags_prov

        bags = int(self.rng["bags"].choice(3, p=probabilities))

        r = self.rng["checkin"]

        # Boarding-pass processing applies to every passenger.
        ci_time = r.exponential(c.ci_mean_pass)

        # Each bag receives its own independent processing-time draw.
        for _ in range(bags):
            ci_time += r.exponential(c.ci_mean_bag)

        # Draw both values even if the other-delay component does not apply.
        # The baseline probability is 1, so everyone receives this component.
        has_delay = r.random() < c.ci_prob_other
        other_delay = r.exponential(c.ci_mean_other)

        if has_delay:
            ci_time += other_delay

        sec_time = self.rng["security"].exponential(c.sec_mean)

        p = Pax(
            kind=kind,
            cls=cls,
            t_arr=t_arr,
            bags=bags,
            ci_time=float(ci_time),
            sec_time=float(sec_time),
            dep=dep,
            early=early,
        )

        self.pax.append(p)
        self.schedule(t_arr, ARRIVE, "arrive", p)

        return p

    def build_arrivals(self):
        """
        Generates arrivals and flight departures.

        Commuter interarrival times are exponential.
        Provincial bookings are binomial, with truncated-normal arrival
        lead times generated independently for each passenger.
        """
        c = self.cfg

        # Skip commuter arrivals when demand is zero.
        if c.comm_rate > 0:
            r = self.rng["commuter"]
            mean_gap = 60.0 / c.comm_rate
            t = r.exponential(mean_gap)

            while t <= c.horizon:
                self.make_pax("comm", "coach", t)
                t += r.exponential(mean_gap)

        # Scheduled flights operate even if no passengers are waiting.
        t = c.comm_offset

        while t <= c.horizon:
            self.schedule(t, DEPART, "depart_comm")
            t += c.comm_every

        r = self.rng["provincial"]

        # The input gives variance, so take its square root for the SD.
        sd = float(np.sqrt(c.arrival_variance))

        # At baseline, start with the 6 AM flight.
        # A flight at time zero would require arrivals before the empty start.
        dep = c.prov_every

        while dep <= c.horizon:
            self.flights[dep] = []

            nb = int(
                r.binomial(
                    c.prov_seats_business,
                    c.prob_occ_business,
                )
            )
            nc = int(
                r.binomial(
                    c.prov_seats_coach,
                    c.prob_occ_coach,
                )
            )

            for cls, count in (("biz", nb), ("coach", nc)):
                for _ in range(count):
                    early = trunc_norm(
                        r,
                        c.arrival_mean,
                        sd,
                        c.arrival_low,
                        c.arrival_high,
                    )

                    p = self.make_pax(
                        kind="prov",
                        cls=cls,
                        t_arr=dep - early,
                        dep=dep,
                        early=early,
                    )

                    self.flights[dep].append(p)

            self.schedule(dep, DEPART, "depart_prov", dep)
            dep += c.prov_every
    
    def start_service(self, stage, cls, t):
        """
        Starts waiting passengers until all available servers are filled.

        Each service start schedules its corresponding completion event.
        """
        pool = self.pools[(stage, cls)]

        while True:
            p = pool.try_start(t)

            if p is None:
                break

            if stage == "ci":
                self.schedule(
                    t + p.ci_time,
                    CI_DONE,
                    "ci_done",
                    p,
                )
            else:
                self.schedule(
                    t + p.sec_time,
                    SEC_DONE,
                    "sec_done",
                    p,
                )

        # Only passengers remaining after free servers are filled
        # count toward the maximum queue length.
        pool.note_queue()

    def on_arrive(self, p, t):
        """Sends an arriving passenger to the appropriate check-in queue."""
        self.arrived += 1

        self.pools[("ci", p.cls)].join(p, t)
        self.start_service("ci", p.cls, t)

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
        """
        self.n_comm_flights += 1
        seats = self.cfg.comm_cap

        while self.gate and seats > 0:
            p = self.gate.popleft()
            p.outcome = "boarded"

            self.gate_waits.append(t - p.t_gate)
            self.comm_boarded += 1
            seats -= 1

        for p in self.gate:
            if not p.left_behind:
                p.left_behind = True
                self.comm_left_behind += 1

    def in_ci(self):
        """Returns the total number waiting or in service at check-in."""
        return (
            self.pools[("ci", "biz")].in_system()
            + self.pools[("ci", "coach")].in_system()
        )

    def in_sec(self):
        """Returns the total number waiting or in service at security."""
        return (
            self.pools[("sec", "biz")].in_system()
            + self.pools[("sec", "coach")].in_system()
        )

    def check(self):
        """
        Checks server capacities and passenger conservation.

        Everyone who arrived must be at check-in, security, the commuter
        gate, or have left the modeled processing system.
        Provincial passengers leave the tracked system after security.
        """
        for pool in self.pools.values():
            assert 0 <= pool.busy <= pool.n, (
                "Busy-server count is outside the pool capacity."
            )

        inside = self.in_ci() + self.in_sec() + len(self.gate)
        left = self.comm_boarded + self.prov_done_sec

        assert self.arrived == len(self.pax), (
            "Some generated passengers did not arrive."
        )

        assert self.arrived == inside + left, (
            f"Passenger count mismatch: {self.arrived} arrived, "
            f"{inside} inside, {left} left."
        )

        for p in self.pax:
            if p.kind == "prov":
                assert p.outcome in ("caught", "missed"), (
                    "A provincial passenger has no flight outcome."
                )

    def run(self):
        """
        Runs one replication and returns its performance measures.

        Events at the horizon are included.
        The simulation does not process events after the horizon.
        """
        if self.has_run:
            raise RuntimeError(
                "Create a new AirportSim object for each replication."
            )

        self.has_run = True
        self.build_arrivals()

        handlers = {
            "arrive": self.on_arrive,
            "ci_done": self.on_ci_done,
            "sec_done": self.on_sec_done,
            "depart_prov": self.on_depart_prov,
            "depart_comm": self.on_depart_comm,
        }

        while self.events:
            t, _, _, event, data = heapq.heappop(self.events)

            if t > self.cfg.horizon:
                break

            handlers[event](data, t)

        for pool in self.pools.values():
            pool.close(self.cfg.horizon)

        self.check()
        return self.results()

    def provincial_fare(self, p):
        """Returns the provincial fare for the passenger's cabin."""
        if p.cls == "biz":
            return self.cfg.fare_business

        return self.cfg.fare_prov_coach

    def results(self):
        """
        Collects station statistics, flight outcomes, and financial results.

        Mean station waits include only passengers who started service.
        Remaining queues are reported separately.
        Commuter gate waits include only passengers who boarded.
        """
        c = self.cfg
        out = {}

        for stage in ("ci", "sec"):
            total_wait = 0.0
            total_started = 0
            busy_area = 0.0
            servers = 0
            queued = 0
            in_service = 0

            for cls in ("biz", "coach"):
                pool = self.pools[(stage, cls)]

                for name, value in pool.summary(c.horizon).items():
                    out[f"{stage}_{cls}_{name}"] = value

                total_wait += sum(pool.waits)
                total_started += len(pool.waits)
                busy_area += pool.area_busy
                servers += pool.n
                queued += len(pool.queue)
                in_service += pool.busy

            out[f"{stage}_wait_all"] = (
                total_wait / total_started
                if total_started else 0.0
            )

            # Combine busy-server time across both cabins.
            # This weights utilization by the number of available servers.
            out[f"{stage}_util_all"] = (
                busy_area / (servers * c.horizon)
                if servers else 0.0
            )

            out[f"{stage}_still_queued"] = queued
            out[f"{stage}_in_service"] = in_service

        prov = [p for p in self.pax if p.kind == "prov"]
        missed = [p for p in prov if p.outcome == "missed"]

        refunded = [
            p for p in missed
            if p.early >= c.prov_refund_min
        ]

        refund_value = sum(
            self.provincial_fare(p) for p in refunded
        )

        out["prov_total"] = len(prov)

        # With no provincial passengers, these percentages are stored as zero.
        # Treat them as not applicable when interpreting a zero-demand test.
        out["pct_missed"] = (
            100.0 * len(missed) / len(prov)
            if prov else 0.0
        )

        out["pct_caught"] = (
            100.0 * (len(prov) - len(missed)) / len(prov)
            if prov else 0.0
        )

        out["refund_count"] = len(refunded)
        out["refund_value"] = refund_value

        out["comm_total"] = sum(
            p.kind == "comm" for p in self.pax
        )
        out["comm_boarded"] = self.comm_boarded

        out["comm_gate_wait"] = (
            sum(self.gate_waits) / len(self.gate_waits)
            if self.gate_waits else 0.0
        )

        out["comm_left_behind"] = self.comm_left_behind
        out["comm_still_at_gate"] = len(self.gate)

        # Provincial revenue is collected for reserved seats.
        # Assumption: commuter revenue is collected only when passengers board.
        # Refunds are deducted separately in the profit calculation.
        prov_revenue = sum(
            self.provincial_fare(p) for p in prov
        )
        comm_revenue = self.comm_boarded * c.fare_comm_coach
        ticket_revenue = prov_revenue + comm_revenue

        flight_cost = (
            self.n_prov_flights * c.prov_operating_cost
            + self.n_comm_flights * c.comm_operating_cost
        )

        # Check-in agents are paid for the full simulation horizon.
        # Divide by 60 to convert minutes to hours.
        staff_cost = (
            (c.ci_business + c.ci_coach)
            * c.agent_wage
            * c.horizon / 60.0
        )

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
        out["staff_ok"] = int(
            staff_cost <= c.staff_limit * ticket_revenue
        )

        out["profit"] = (
            ticket_revenue
            - refund_value
            - flight_cost
            - staff_cost
        )

        return out

def run_one(cfg, seed_seq):
    """
    Runs one independent replication.

    :param cfg: Simulation configuration
    :param seed_seq: Child SeedSequence assigned to this replication
    :return: Dictionary of replication-level performance measures
    """
    streams = make_streams(seed_seq)
    simulation = AirportSim(cfg, streams)

    return simulation.run()
    

    