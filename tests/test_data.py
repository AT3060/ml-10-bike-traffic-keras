import io
import zipfile

import pandas as pd

from bikes.data import SITES, combine, hourly_bikes, read_bikes, read_dwd, to_local_time


def make_zip(files):
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return content.getvalue()


def test_hours_with_missing_quarters_are_left_out():
    times = pd.date_range("2026-05-04 07:00", periods=7, freq="15min")  # the second hour has only 3 quarters
    hours = hourly_bikes(pd.DataFrame({"time": times, "bikes": [1, 2, 3, 4, 5, 6, 7]}))
    assert hours["bikes"].tolist() == [10]


def test_reads_the_sum_column_and_ignores_old_years():
    month = "Datetime,Sum,In,Out\n" + "\n".join(f"2026-01-01 00:{m:02d},10,4,6" for m in (0, 15, 30, 45))
    files = {f"repo/{site}/2026-01.csv": month for site in SITES}
    files |= {f"repo/{site}/2019-01.csv": month.replace("2026", "2019") for site in SITES}
    table = read_bikes(make_zip(files))
    assert len(table) == len(SITES)
    assert set(table["bikes"]) == {40}


def test_dwd_file_with_missing_value():
    text = (
        "STATIONS_ID;MESS_DATUM;QN_8;  R1;RS_IND;eor\n"
        "1766;2026010100;3;   0.4;1;eor\n1766;2026010101;3;-999;-999;eor\n"
    )
    table = read_dwd(make_zip({"produkt_rr_stunde.txt": text, "Metadaten.txt": ""}), "R1", "rain_mm")
    assert table["rain_mm"][0] == 0.4
    assert pd.isna(table["rain_mm"][1])


def test_utc_becomes_german_time():
    utc = pd.Series(pd.to_datetime(["2026-01-15 06:00", "2026-07-15 06:00"]))
    assert to_local_time(utc).dt.hour.tolist() == [7, 8]  # winter +1, summer +2


def test_hours_without_weather_are_dropped():
    times = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00"])
    bikes = pd.DataFrame({"time": times, "bikes": [5, 6], "site": "Neutor"})
    weather = pd.DataFrame({"time": times[:1], "temperature": [3.14], "rain_mm": [0.0], "wind_ms": [2.0]})
    table = combine(bikes, weather)
    assert table["bikes"].tolist() == [5]
    assert table["temperature"][0] == 3.1
