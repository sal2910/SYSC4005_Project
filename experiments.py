"""Experiment driver.  Examples:
    python experiments.py pilot --n 10
    python experiments.py baseline --n 30
    python experiments.py alternatives --n 30
    python experiments.py sensitivity --n 30
Replication-level output needs to be written to results/*.csv (needed for the submission package)."""
from config import Config
import pandas as pd
from dataclasses import replace
from Model import AirportSim

MASTER_SEED = 4005


def run_config() -> pd.DataFrame:
    """
    Runs the experiment and stores data in a dataframe.
    :return: a DataFrame containing all experiment data
    """


def alt_config() -> Config:
    """Alternative configuration for experiments. Specifically for the number of baseline
    business and coach servers at the check-in counter.

    Can have up to 6 total check-in counters.
    """


def save(df, name):
    """Saves results to a csv file.

    :param df: Dataframe
    :param name: Name of frame"""


def main():
    """Runs experiments."""


if __name__ == "__main__":
    main()