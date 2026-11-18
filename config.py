"""All experiment parameters live here. Change values via dataclasses.replace(cfg, ...),
never by editing Model.py. Time unit: MINUTES."""

from dataclasses import dataclass

# frozen makes instances read-only. Config can't be changed by accident mid-experiment
@dataclass(frozen=True)
class Config:
    horizon: float = 7 * 24 * 60    # simulated horizon time (7 days) in minutes

    # Regional Commuter service to Ottawa
    comm_rate: float = 40.0    # Commuter Poisson arrival rate, per hour (40 people per hour)
    comm_cap: int = 40       # Seats per commuter flight
    comm_every: float = 60.0   # Minutes between commuter flight
    comm_offset: float = 30.0  # First commuter flight is at minute 30, then every hour after that

    # Provincial service to Calgary
    prov_every: float = 360.0  # Provincial flights are every 6 hours (6 * 60 = 360)
    prov_seats_business: int = 40     # Number of provincial business seats
    prov_seats_coach: int = 140  # Number of provincial coach seats
    prob_occ_business: float = 0.75     # Prob that business seat is occupied
    prob_occ_coach: float = 0.85   # Prob that coach seat is occupied

    arrival_mean: float = 75.0     # Untruncated mean
    arrival_variance: float = 50.0 # Untruncated variance

    # Truncation limits = mean +/- ~4.2 sd (sd = sqrt(50) ~ 7.07). Physically: nobody shows up
    # less than 45 min or more than 105 min before departure. Removes < 0.01% of the mass,
    # and 105 > 90 so the refund rule can still trigger.
    arrival_low: float = 45.0      # truncation lower limit (min before departure)
    arrival_high: float = 105.0    # truncation upper limit (min before departure)

    prov_refund_min: float = 90.0   # a missed provincial passenger who arrived at least this early must be refunded

    # number of checked bags: P(0), P(1), P(2)
    bags_comm: tuple = (0.70, 0.25, 0.05)
    bags_prov: tuple = (0.30, 0.50, 0.20)

    # Check-in counters + means
    ci_business: int = 1
    ci_coach: int = 3
    ci_mean_pass: float = 2.0
    ci_mean_bag: float = 1.0
    ci_mean_other: float = 3.0
    ci_prob_other: float = 1.0     # prob. a passenger has 'other problems/delays' (1.0 = everyone, literal spec reading)

    # Security Resources
    sec_business: int = 1
    sec_coach: int = 2
    sec_mean: float = 3.0

    # Money/Fare
    fare_business: float = 1000.0
    fare_prov_coach: float = 500.0
    fare_comm_coach: float = 200.0
    prov_operating_cost: float= 12000.0
    comm_operating_cost: float = 1500.0
    agent_wage: float = 35.0
    staff_limit: float = 0.05      # check-in staffing cost must be <= 5% of ticket revenue

    max_checkin_counters: int = 6
