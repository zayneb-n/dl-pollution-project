"""Loading and basic cleaning of the UCI Air Quality dataset (part A)."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import DATA_RAW

TARGET = "CO(GT)"

# The eight inputs imposed by the project: five gas sensors + weather
SENSOR_INPUTS = [
    "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)",
    "T", "RH", "AH",
]

# Reference analyser measurements: never allowed as inputs
REFERENCE_COLUMNS = ["CO(GT)", "NMHC(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"]

MISSING_CODE = -200  # missing-value code used by this dataset


def find_csv() -> Path:
    """Locate AirQualityUCI.csv inside the extracted archive."""
    matches = list((DATA_RAW / "air_quality").rglob("AirQualityUCI.csv"))
    if len(matches) != 1:
        raise FileNotFoundError("AirQualityUCI.csv not found: run python data/download.py")
    return matches[0]


def load_air_quality() -> pd.DataFrame:
    """Read the CSV, build a datetime index and turn -200 into NaN.

    No row is removed here except fully empty ones, so that the notebooks can
    report every data loss explicitly.
    """
    df = pd.read_csv(find_csv(), sep=";", decimal=",")

    # The file ends with empty separators: drop empty columns and empty rows
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    df.columns = df.columns.str.strip()

    # Date is dd/mm/yyyy and Time is HH.MM.SS
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S"
    )
    df = df.drop(columns=["Date", "Time"]).set_index("datetime").sort_index()

    return df.replace(MISSING_CODE, np.nan)
