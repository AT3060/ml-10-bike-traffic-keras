"""Build one table with the hourly bicycle counts and the weather in Münster.

Bicycles: Stadt Münster, https://github.com/od-ms/radverkehr-zaehlstellen, dl-de/by-2-0
Weather:  Deutscher Wetterdienst, station Münster/Osnabrück (01766), CC BY 4.0

Create the table with: python -m bikes.data
"""

import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

# The exact version of the city's data from 1 January 2027, so that everybody gets the same table
VERSION = "70ab578e3c2b89a0fd2c4525c7ea78ec2bbc6ace"
BIKES_URL = f"https://github.com/od-ms/radverkehr-zaehlstellen/archive/{VERSION}.zip"
DWD_URL = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly"
FIRST_YEAR = 2022  # the years before were changed by Covid-19
TABLE = Path("data/bikes.csv.gz")

# Wolbecker Straße (100020113) is not used: it starts in 2023 and its counts drop by half in August 2025
SITES = {
    "100031297": "Promenade",
    "100031300": "Hafenstraße",
    "100034978": "Gartenstraße",
    "100034980": "Hammer Straße",
    "100034981": "Weseler Straße",
    "100034982": "Hüfferstraße",
    "100034983": "Warendorfer Straße",
    "100035541": "Neutor",
    "100053305": "Kanalpromenade",
}
# folder: (code in the file name, original column, new column)
WEATHER = {
    "air_temperature": ("TU", "TT_TU", "temperature"),
    "precipitation": ("RR", "R1", "rain_mm"),
    "wind": ("FF", "F", "wind_ms"),
}


def download(url, file):
    """Download a file once and return its content."""
    file = Path("data/raw") / file
    if not file.exists():
        print("Downloading", url)
        response = requests.get(url, timeout=300)
        response.raise_for_status()
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(response.content)
    return file.read_bytes()


def hourly_bikes(quarters):
    """Add up the four quarter-hours. Hours with missing quarters are left out."""
    hours = quarters.groupby(quarters["time"].dt.floor("h"))["bikes"].agg(["sum", "count"])
    return hours.loc[hours["count"] == 4, "sum"].astype(int).rename("bikes").reset_index()


def read_bikes(content):
    """Read the monthly files of all sites from the zip file of the city."""
    sites = []
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for site, name in SITES.items():
            months = []
            for file in sorted(archive.namelist()):
                match = re.search(rf"/{site}/(\d{{4}})-\d\d\.csv$", file)
                if match and int(match.group(1)) >= FIRST_YEAR:
                    # Column 0 is the time, column 1 the sum of both directions
                    month = pd.read_csv(archive.open(file), usecols=[0, 1])
                    month.columns = ["time", "bikes"]
                    months.append(month)
            quarters = pd.concat(months)
            quarters["time"] = pd.to_datetime(quarters["time"])
            sites.append(hourly_bikes(quarters).assign(site=name))
    return pd.concat(sites, ignore_index=True)


def to_local_time(utc):
    """DWD uses UTC, the city uses German time (with summer time)."""
    return utc.dt.tz_localize("UTC").dt.tz_convert("Europe/Berlin").dt.tz_localize(None)


def read_dwd(content, column, name):
    """Read one zip file of the DWD and return the columns time and name."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        file = next(f for f in archive.namelist() if f.startswith("produkt_"))
        raw = pd.read_csv(archive.open(file), sep=";", skipinitialspace=True)
    raw.columns = raw.columns.str.strip()
    time = pd.to_datetime(raw["MESS_DATUM"].astype(str), format="%Y%m%d%H")
    values = raw[column].where(raw[column] > -999)  # -999 means missing
    return pd.DataFrame({"time": time, name: values})


def get_weather():
    """Download temperature, rain and wind. Short gaps (up to 3 hours) are filled."""
    tables = []
    for folder, (code, column, name) in WEATHER.items():
        page = requests.get(f"{DWD_URL}/{folder}/historical/", timeout=120)
        page.raise_for_status()
        old = re.search(rf"stundenwerte_{code}_01766_\d+_\d+_hist\.zip", page.text).group()
        new = f"stundenwerte_{code}_01766_akt.zip"
        parts = [
            read_dwd(download(f"{DWD_URL}/{folder}/historical/{old}", old), column, name),
            read_dwd(download(f"{DWD_URL}/{folder}/recent/{new}", new), column, name),
        ]
        table = pd.concat(parts).drop_duplicates("time").set_index("time").sort_index()
        tables.append(table[table.index.year >= FIRST_YEAR - 1])
    weather = pd.concat(tables, axis=1, sort=True).asfreq("h").interpolate(limit=3).reset_index()
    weather["time"] = to_local_time(weather["time"])
    # In October one hour exists twice. We keep the first one.
    return weather.drop_duplicates("time")


def combine(bikes, weather):
    """Join bicycles and weather and drop hours without weather."""
    table = bikes.merge(weather, on="time", how="left")
    missing = table[["temperature", "rain_mm", "wind_ms"]].isna().any(axis=1)
    print(f"Hours without weather: {missing.mean():.2%}")
    return table[~missing].round({"temperature": 1, "rain_mm": 1, "wind_ms": 1}).reset_index(drop=True)


def load(path=TABLE):
    """Load the finished table."""
    return pd.read_csv(path, parse_dates=["time"])


if __name__ == "__main__":
    table = combine(read_bikes(download(BIKES_URL, "bikes.zip")), get_weather())
    TABLE.parent.mkdir(exist_ok=True)
    table.to_csv(TABLE, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"{len(table):,} hours from {table['site'].nunique()} sites saved in {TABLE}")
    print(
        table.groupby(table["time"].dt.year)[["bikes", "temperature", "rain_mm", "wind_ms"]].mean().round(2)
    )
