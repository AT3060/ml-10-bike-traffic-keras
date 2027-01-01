"""Turn the table into numbers for the neural networks."""

import holidays
import numpy as np

SITES = [
    "Gartenstraße",
    "Hafenstraße",
    "Hammer Straße",
    "Hüfferstraße",
    "Kanalpromenade",
    "Neutor",
    "Promenade",
    "Warendorfer Straße",
    "Weseler Straße",
]
# Number of different values of each category
CATEGORIES = {"site_id": len(SITES), "hour": 24, "weekday": 7, "week": 53}
NUMBERS = ["holiday", "season_sin", "season_cos", "temperature_scaled", "rain_scaled", "wind_scaled"]


def add_features(table):
    """Add calendar and weather features. Nothing is learned from the data, so there is no leakage."""
    table = table.copy()
    time = table["time"].dt
    public = holidays.country_holidays("DE", subdiv="NW", years=range(time.year.min(), time.year.max() + 1))
    table["site_id"] = table["site"].map(SITES.index)
    table["hour"] = time.hour
    table["weekday"] = time.day_of_week  # 0 = Monday
    table["week"] = (time.day_of_year - 1) // 7
    table["holiday"] = time.date.isin(list(public)).astype(int)
    angle = 2 * np.pi * time.day_of_year / 365.25
    table["season_sin"], table["season_cos"] = np.sin(angle), np.cos(angle)
    # Fixed values close to the mean and standard deviation
    table["temperature_scaled"] = (table["temperature"] - 11) / 7
    table["rain_scaled"] = np.log1p(table["rain_mm"])
    table["wind_scaled"] = (table["wind_ms"] - 3) / 2
    return table


def to_matrix(table):
    """One table of numbers for simple models: site, hour and weekday become 0/1 columns."""
    parts = [np.eye(CATEGORIES[name])[table[name]] for name in ["site_id", "hour", "weekday"]]
    return np.column_stack([*parts, table[NUMBERS]]).astype("float32")


def to_inputs(table):
    """Separate inputs for the network with embeddings."""
    inputs = {name: table[name].to_numpy("int32") for name in CATEGORIES}
    inputs["numbers"] = table[NUMBERS].to_numpy("float32")
    return inputs
