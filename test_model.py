"""Verification and credibility tests for the SFMA simulator.

Run from the project folder:   python -m unittest -v test_model

VERIFICATION (is the code a correct implementation of the conceptual model?)  Three techniques:
    V1. Event trace for a small number of passengers          -> class V1_EventTrace
    V2. Deterministic test cases with hand-calculable results  -> class V2_HandCalculated
    V3. Passenger conservation / counting checks               -> class V3_Conservation

CREDIBILITY (does the model behave reasonably?)  Two checks:
    C1. Comparison with a simplified queueing calculation (M/M/3 and Little's law)
                                                               -> class C1_QueueingTheory
    C2. Comparison with expected qualitative behaviour         -> class C2_ExpectedBehaviour

LIMITATION: no real operational data for SFMA were provided, so the model is NOT validated against
observed airport performance. C1 and C2 only show that it agrees with queueing theory and with
common sense; they cannot show that the parameters or the system structure match a real airport.
"""

import math
import unittest
from dataclasses import replace

import numpy as np

from Model import AirportSim, Demand, Pax, run_one
from Rng import make_streams
from Stats import ci95
from config import Config


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def streams(seed=1):
    return make_streams(np.random.SeedSequence(seed))


def pax(kind, cls, t_arr, ci, sec, dep=0.0, early=0.0, bags=0):
    """A scripted passenger with fixed (non-random) service times."""
    return Pax(kind, cls, float(t_arr), bags, float(ci), float(sec), float(dep), float(early))


def run_script(cfg, passengers, comm_deps=(), prov_deps=(), trace=False):
    """Runs a scripted scenario. Returns (simulation, results)."""
    sim = AirportSim(cfg, streams(), trace=trace)
    res = sim.run(demand=Demand(list(passengers), list(comm_deps), list(prov_deps)))
    return sim, res


# One server per pool and a short horizon, so every number below can be checked by hand.
SMALL = Config(horizon=100.0, ci_business=1, ci_coach=1, sec_business=1, sec_coach=1, comm_cap=2)


# ========================================================================================
# V1. EVENT TRACE
# ----------------------------------------------------------------------------------------
# Technique: run a few passengers with fixed service times and compare the complete list of
# events, in order, with the sequence worked out by hand from the conceptual model.
# This checks the event logic itself: which event follows which, and in what order.
# ========================================================================================
class V1_EventTrace(unittest.TestCase):

    def test_trace_single_provincial_passenger(self):
        # Business passenger: arrives 0, check-in takes 2, security takes 3, flight leaves at 10.
        sim, _ = run_script(SMALL, [pax("prov", "biz", 0, 2, 3, dep=10, early=10)],
                            prov_deps=[10], trace=True)
        self.assertEqual(sim.trace, [(0.0, "arrive", 0),
                                     (2.0, "ci_done", 0),
                                     (5.0, "sec_done", 0),
                                     (10.0, "depart_prov", 10)])

    def test_trace_two_commuters_sharing_one_counter(self):
        # A arrives 0, B arrives 1; one coach counter, check-in 5 min each, security 1 min each.
        #   A: check-in 0-5, security 5-6 -> gate at 6
        #   B: waits for the counter until 5, check-in 5-10, security 10-11 -> gate at 11
        # The commuter flight at 30 boards both.
        people = [pax("comm", "coach", 0, 5, 1), pax("comm", "coach", 1, 5, 1)]
        sim, _ = run_script(SMALL, people, comm_deps=[30], trace=True)
        self.assertEqual(sim.trace, [(0.0, "arrive", 0),
                                     (1.0, "arrive", 1),
                                     (5.0, "ci_done", 0),
                                     (6.0, "sec_done", 0),
                                     (10.0, "ci_done", 1),
                                     (11.0, "sec_done", 1),
                                     (30.0, "depart_comm", None)])
        self.assertEqual([p.outcome for p in sim.pax], ["boarded", "boarded"])

    def test_trace_shows_tie_rule_completion_before_arrival(self):
        # A finishes check-in at exactly t = 5 when B arrives. The event-ordering rule says the
        # completion is handled first, so the counter is free when B arrives and B does not queue.
        people = [pax("comm", "coach", 0, 5, 1), pax("comm", "coach", 5, 5, 1)]
        sim, res = run_script(SMALL, people, trace=True)
        self.assertEqual(sim.trace[:3], [(0.0, "arrive", 0), (5.0, "ci_done", 0), (5.0, "arrive", 1)])
        self.assertEqual(res["ci_coach_wait"], 0.0)
        self.assertEqual(res["ci_coach_max_q"], 0)


# ========================================================================================
# V2. HAND-CALCULABLE TEST CASES
# ----------------------------------------------------------------------------------------
# Technique: small deterministic scenarios (fixed service times, one server per pool) whose
# statistics, flight outcomes and money amounts were computed by hand BEFORE running the code.
# This checks the calculations: waits, queue lengths, utilisation, refunds, profit.
# ========================================================================================
class V2_HandCalculated(unittest.TestCase):

    def test_provincial_passenger_catches_flight(self):
        # arrive 0, check-in done 2, security done 5 <= departure 10
        sim, r = run_script(SMALL, [pax("prov", "biz", 0, 2, 3, dep=10, early=10)], prov_deps=[10])
        self.assertEqual(sim.pax[0].outcome, "caught")
        self.assertEqual(r["pct_missed"], 0.0)

    def test_provincial_passenger_misses_flight_without_refund(self):
        # security done at 5 > departure 4; arrived only 4 min early -> no refund
        sim, r = run_script(SMALL, [pax("prov", "biz", 0, 2, 3, dep=4, early=4)], prov_deps=[4])
        self.assertEqual(sim.pax[0].outcome, "missed")
        self.assertEqual(r["pct_missed"], 100.0)
        self.assertEqual(r["refund_count"], 0)
        self.assertEqual(r["refund_value"], 0.0)

    def test_finishing_exactly_at_departure_catches_flight(self):
        # Spec: "at or before the scheduled departure time catches the flight".
        sim, r = run_script(SMALL, [pax("prov", "biz", 0, 2, 3, dep=5, early=5)], prov_deps=[5])
        self.assertEqual(sim.pax[0].outcome, "caught")

    def test_refund_only_if_passenger_arrived_at_least_90_minutes_early(self):
        early_pax = pax("prov", "biz", 0, 96, 3, dep=95, early=95)         # 95 min early, misses
        late_pax = pax("prov", "coach", 5.1, 100, 3, dep=95, early=89.9)   # 89.9 min early, misses
        sim, r = run_script(SMALL, [early_pax, late_pax], prov_deps=[95])
        self.assertEqual(r["pct_missed"], 100.0)
        self.assertEqual(r["refund_count"], 1)
        self.assertEqual(r["refund_value"], SMALL.fare_business)           # only the business fare

    def test_fifo_queue_statistics(self):
        # Two commuters, one coach counter, check-in 5 min each.
        # A: 0 -> 5.  B arrives at 1, waits 4 min, 5 -> 10.
        sim, r = run_script(SMALL, [pax("comm", "coach", 0, 5, 1), pax("comm", "coach", 1, 5, 1)])
        self.assertAlmostEqual(r["ci_coach_wait"], 2.0)                    # (0 + 4) / 2
        self.assertEqual(r["ci_coach_max_q"], 1)
        self.assertAlmostEqual(r["ci_coach_mean_q"], 4.0 / 100.0)          # one waiter for 4 of 100 min
        self.assertAlmostEqual(r["ci_coach_util"], 10.0 / 100.0)           # busy from 0 to 10
        self.assertAlmostEqual(r["sec_coach_util"], 2.0 / 100.0)           # 1 min each
        self.assertEqual(r["ci_coach_served"], 2)

    def test_commuter_gate_capacity_and_waits(self):
        # Three commuters reach the gate at 2, 3 and 4. Flights at 30 and 90 hold 2 seats.
        # Flight 30 boards the first two (waits 28, 27); the third is left behind, boards at 90
        # (wait 86).  Mean gate wait = (28 + 27 + 86) / 3 = 47.
        people = [pax("comm", "coach", 0, 1, 1) for _ in range(3)]
        sim, r = run_script(SMALL, people, comm_deps=[30, 90])
        self.assertEqual(r["comm_boarded"], 3)
        self.assertEqual(r["comm_left_behind"], 1)
        self.assertAlmostEqual(r["comm_gate_wait"], 47.0)

    def test_left_behind_is_counted_once_per_passenger(self):
        # Capacity 1, flights at 30, 60, 90. p1..p3 are at the gate by time 4, p4 by time 42.
        #   flight 30: p1 boards; p2, p3 left behind               -> 2
        #   flight 60: p2 boards; p3 already counted, p4 is new     -> 3
        #   flight 90: p3 boards; p4 already counted                -> 3
        cfg = replace(SMALL, comm_cap=1)
        people = [pax("comm", "coach", 0, 1, 1) for _ in range(3)] + [pax("comm", "coach", 40, 1, 1)]
        sim, r = run_script(cfg, people, comm_deps=[30, 60, 90])
        self.assertEqual(r["comm_boarded"], 3)
        self.assertEqual(r["comm_left_behind"], 3)
        self.assertEqual(r["comm_still_at_gate"], 1)

    def test_financial_results(self):
        # One caught business passenger, one commuter who boards, one flight of each type.
        people = [pax("prov", "biz", 0, 2, 3, dep=10, early=10), pax("comm", "coach", 0, 1, 1)]
        sim, r = run_script(SMALL, people, comm_deps=[30], prov_deps=[10])
        self.assertEqual(r["ticket_revenue"], 1000.0 + 200.0)
        self.assertEqual(r["flight_cost"], 12000.0 + 1500.0)
        self.assertAlmostEqual(r["staff_cost"], 2 * 35.0 * 100.0 / 60.0)   # 2 agents for 100 min
        self.assertAlmostEqual(r["profit"], 1200.0 - 13500.0 - r["staff_cost"])


# ========================================================================================
# V3. PASSENGER CONSERVATION / COUNTING CHECKS
# ----------------------------------------------------------------------------------------
# Technique: at the end of a run, every passenger must be somewhere. These identities must hold
# for ANY configuration and seed, so they are tested on the full model with random demand:
#   everyone who arrived = still at check-in + still at security + at the gate + has left
# plus two "flow" identities (arrivals -> check-in starts, check-in completions -> security starts).
# ========================================================================================
class V3_Conservation(unittest.TestCase):
    CONFIGS = (Config(),                                          # baseline (queues never clear)
               replace(Config(), ci_business=2, ci_coach=4),      # alternative staffing
               replace(Config(), comm_rate=20.0, sec_coach=3),    # light load, queues clear
               replace(Config(), ci_prob_other=0.2, sec_coach=4))

    def run_sim(self, cfg, seed):
        sim = AirportSim(cfg, streams(seed))
        return sim, sim.run()

    def test_every_passenger_is_somewhere(self):
        for cfg in self.CONFIGS:
            for seed in range(3):
                sim, r = self.run_sim(cfg, seed)

                inside = (r["ci_still_queued"] + r["ci_in_service"]
                          + r["sec_still_queued"] + r["sec_in_service"]
                          + r["comm_still_at_gate"])
                left = r["comm_boarded"] + sim.prov_done_sec   # commuters flown + provincial done

                self.assertEqual(sim.arrived, len(sim.pax))
                self.assertEqual(r["comm_total"] + r["prov_total"], sim.arrived)
                self.assertEqual(sim.arrived, inside + left)

    def test_every_arrival_started_check_in_or_is_still_queued(self):
        for cfg in self.CONFIGS:
            sim, r = self.run_sim(cfg, 7)
            started_ci = r["ci_biz_served"] + r["ci_coach_served"]
            self.assertEqual(sim.arrived, started_ci + r["ci_still_queued"])

    def test_everyone_who_finished_check_in_started_security_or_is_queued(self):
        for cfg in self.CONFIGS:
            sim, r = self.run_sim(cfg, 7)
            started_ci = r["ci_biz_served"] + r["ci_coach_served"]
            started_sec = r["sec_biz_served"] + r["sec_coach_served"]
            finished_ci = started_ci - r["ci_in_service"]
            self.assertEqual(finished_ci, started_sec + r["sec_still_queued"])

    def test_flight_outcomes_add_up(self):
        for cfg in self.CONFIGS:
            sim, r = self.run_sim(cfg, 7)
            prov = [p for p in sim.pax if p.kind == "prov"]
            comm = [p for p in sim.pax if p.kind == "comm"]
            caught = sum(p.outcome == "caught" for p in prov)
            missed = sum(p.outcome == "missed" for p in prov)
            boarded = sum(p.outcome == "boarded" for p in comm)

            self.assertEqual(caught + missed, len(prov))            # every provincial passenger has an outcome
            self.assertAlmostEqual(r["pct_missed"], 100.0 * missed / len(prov))
            self.assertAlmostEqual(r["pct_caught"] + r["pct_missed"], 100.0)
            self.assertEqual(boarded, r["comm_boarded"])            # reported count = counted outcomes
            self.assertLessEqual(boarded + r["comm_still_at_gate"], len(comm))

    def test_counts_in_a_hand_built_unfinished_run(self):
        # Three commuters arrive at 0 and need 200 min of check-in; the run ends at 100.
        # One counter: 1 in service, 2 waiting, nobody has reached security or the gate.
        people = [pax("comm", "coach", 0, 200, 1) for _ in range(3)]
        sim, r = run_script(SMALL, people)
        self.assertEqual(r["ci_coach_in_service"], 1)
        self.assertEqual(r["ci_coach_still_queued"], 2)
        self.assertEqual(r["sec_still_queued"] + r["sec_in_service"] + r["comm_still_at_gate"], 0)
        self.assertEqual(r["comm_boarded"], 0)


# ========================================================================================
# C1. CREDIBILITY: COMPARISON WITH A SIMPLIFIED QUEUEING CALCULATION
# ----------------------------------------------------------------------------------------
# If everything except commuter check-in is switched off, check-in is an M/M/3 queue:
#   Poisson arrivals, rate 1 per minute (60/hr); service = boarding pass only, Exp(mean 2);
#   3 counters.  Utilisation rho = (1 / 0.5) / 3 = 2/3.
# Erlang C gives the exact mean wait in queue, and Little's law gives the mean queue length.
# The simulation (20 replications, 7 days each) should agree with these formulas.
# ========================================================================================
def erlang_c_wait(arrival_rate, service_rate, servers):
    """Mean wait in queue of an M/M/c system (Erlang C)."""
    a = arrival_rate / service_rate
    rho = a / servers
    top = a ** servers / math.factorial(servers) / (1.0 - rho)
    bottom = sum(a ** k / math.factorial(k) for k in range(servers)) + top
    return (top / bottom) / (servers * service_rate - arrival_rate)


class C1_QueueingTheory(unittest.TestCase):
    def test_checkin_station_matches_mm3_formulas(self):
        cfg = replace(Config(), comm_rate=60.0, bags_comm=(1.0, 0.0, 0.0), ci_prob_other=0.0,
                      prov_seats_business=0, prov_seats_coach=0, ci_coach=3, sec_coach=50)

        runs = [run_one(cfg, s) for s in np.random.SeedSequence(2026).spawn(20)]
        wq_theory = erlang_c_wait(1.0, 0.5, 3)            # about 0.889 min

        wait, _, wait_hw = ci95([r["ci_coach_wait"] for r in runs])
        queue, _, _ = ci95([r["ci_coach_mean_q"] for r in runs])
        util, _, _ = ci95([r["ci_coach_util"] for r in runs])

        self.assertAlmostEqual(wait, wq_theory, delta=max(0.05 * wq_theory, 2 * wait_hw))
        self.assertAlmostEqual(queue, 1.0 * wq_theory, delta=0.05)    # Little's law: Lq = lambda * Wq
        self.assertAlmostEqual(util, 2.0 / 3.0, delta=0.01)           # rho = lambda / (c * mu)


# ========================================================================================
# C2. CREDIBILITY: COMPARISON WITH EXPECTED QUALITATIVE BEHAVIOUR
# ----------------------------------------------------------------------------------------
# Without real data we can still ask whether the model reacts to changes in the direction an
# airport manager would expect. The same seeds are used for every setting (common random
# numbers), so each comparison holds replication by replication, not just on average:
#   * more coach check-in counters       -> shorter coach check-in waits
#   * more business check-in counters    -> shorter business check-in waits
#   * more commuter demand               -> longer coach check-in waits
#   * more coach security servers        -> shorter coach security waits
# ========================================================================================
class C2_ExpectedBehaviour(unittest.TestCase):
    SEEDS = np.random.SeedSequence(2026).spawn(4)

    def values(self, cfg, key):
        return [run_one(cfg, s)[key] for s in self.SEEDS]

    def assert_strictly_decreasing(self, series):
        """Each later setting must give a smaller value than the one before it in EVERY replication."""
        for earlier, later in zip(series, series[1:]):
            for a, b in zip(earlier, later):
                self.assertLess(b, a)

    def test_more_coach_checkin_counters_shorten_coach_waits(self):
        series = [self.values(replace(Config(), ci_coach=c), "ci_coach_wait") for c in (3, 4, 5)]
        self.assert_strictly_decreasing(series)

    def test_more_business_checkin_counters_shorten_business_waits(self):
        series = [self.values(replace(Config(), ci_business=b), "ci_biz_wait") for b in (1, 2)]
        self.assert_strictly_decreasing(series)

    def test_more_commuter_demand_lengthens_coach_waits(self):
        # listed from high demand to low demand, so waits must fall along the list
        series = [self.values(replace(Config(), comm_rate=rate), "ci_coach_wait") for rate in (50.0, 40.0, 30.0)]
        self.assert_strictly_decreasing(series)

    def test_more_coach_security_servers_shorten_security_waits(self):
        series = [self.values(replace(Config(), sec_coach=s), "sec_coach_wait") for s in (2, 3, 4)]
        self.assert_strictly_decreasing(series)


if __name__ == "__main__":
    unittest.main(verbosity=2)