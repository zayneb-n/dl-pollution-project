"""Loading of one station of the Beijing Multi-Site Air Quality dataset (part C)."""
import pandas as pd

from src.utils import DATA_RAW

TARGET = "PM2.5"
POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wd"]


def find_station_csv(station: str):
    """Locate the CSV file of one station inside the extracted archive."""
    matches = list((DATA_RAW / "beijing").rglob(f"*{station}*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one file for {station}, found {len(matches)}")
    return matches[0]


def load_station(station: str = "Gucheng") -> tuple[pd.DataFrame, dict]:
    """Read one station and put it on a complete hourly grid.

    Missing hours become explicit NaN rows, so that two hours that are not
    consecutive can never be treated as if they followed each other.
    Returns the data and a small report of what was changed.
    """
    raw = pd.read_csv(find_station_csv(station))
    raw["datetime"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
    df = raw.drop(columns=["No", "year", "month", "day", "hour", "station"])
    df = df.set_index("datetime").sort_index()

    n_duplicates = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="first")]

    full_grid = pd.date_range(df.index.min(), df.index.max(), freq="h")
    report = {
        "rows_in_file": len(raw),
        "duplicate_hours_removed": n_duplicates,
        "hours_added_by_reindex": len(full_grid) - len(df),
    }
    df = df.reindex(full_grid)
    df.index.name = "datetime"
    return df, report
