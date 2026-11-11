from dataclasses import dataclass

# frozen makes instances read-only. Config can't be changed by accident mid-experiment
@dataclass(frozen=True)
class Config:
    horizon: float = 7 * 24 * 60    # simulated horizon time (7 days) in minutes

    comm_rate: float = 40.0    # Commuter Poisson arrival rate, per hour (40 people per hour)
    comm_cap: int = 40       # Seats per commuter flight
    comm_every: float = 60.0   # Minutes between commuter flight
    comm_offset: float = 30.0  # First commuter flight is at minute 30, then every hour after that

    prov_every: float = 360.0  # Provincial flights are every 6 hours (6 * 60 = 360)
    prov_seats_business: int = 40     # Number of provincial business seats
    prov_seats_coach: int = 140  # Number of provincial coach seats
    prob_occ_business: float = 0.75     # Prob that business seat is occupied
    prob_occ_coach: float = 0.85   # Prob that coach seat is occupied

    arrival_mean: float = 75.0     # Untruncated mean
    arrival_variance: float = 50.0 # Untruncated variance

    # arrival_low =       # truncation lower limit, WE MUST CHOOSE
    # arrival_high =      # truncation upper limit, WE MUST CHOOSE

    prov_refund_min: float = 90.0   # a missed provincial passenger who arrived at least this early must be refunded

    # number of checked bags: P(0), P(1), P(2)
    bags_comm: tuple = (0.70, 0.25, 0.05)
    bags_prov: tuple = (0.30, 0.50, 0.20)