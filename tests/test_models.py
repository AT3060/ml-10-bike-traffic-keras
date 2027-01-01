import keras
import numpy as np
import pandas as pd
import pytest

from bikes.features import SITES, add_features, to_inputs, to_matrix
from bikes.models import predict, simple_network, train, wide_and_deep


@pytest.fixture
def table():
    times = pd.date_range("2026-01-01", periods=200, freq="h")
    site = [SITES[i % len(SITES)] for i in range(200)]
    weather = {"temperature": 11.0, "rain_mm": 0.0, "wind_ms": 3.0}
    return add_features(pd.DataFrame({"time": times, "site": site, "bikes": times.hour, **weather}))


def test_calendar_features(table):
    assert table["holiday"][0] == 1  # 1 January
    assert table["holiday"][24] == 0
    assert table["weekday"][0] == 3  # Thursday
    assert table["hour"][30] == 6


def test_last_day_of_a_leap_year_has_a_valid_week():
    day = pd.DataFrame({"time": pd.to_datetime(["2024-12-31"]), "site": ["Neutor"]})
    day[["temperature", "rain_mm", "wind_ms"]] = 0.0
    assert add_features(day)["week"][0] == 52


def test_matrix_has_one_active_column_per_category(table):
    matrix = to_matrix(table)
    assert matrix.shape == (200, 9 + 24 + 7 + 6)
    assert (matrix[:, :40].sum(axis=1) == 3).all()


def test_predictions_are_never_negative(table):
    assert (predict(wide_and_deep(units=(8,)), to_inputs(table)) >= 0).all()


def test_network_learns_a_simple_pattern(table):
    keras.utils.set_random_seed(0)
    data = (to_matrix(table), table["bikes"].to_numpy())
    model = simple_network(data[0].shape[1], units=(16,))
    history = train(model, data, data, learning_rate=0.01, batch_size=32, epochs=30).history
    assert history["mae"][-1] < history["mae"][0] / 2


def test_saved_model_gives_the_same_predictions(table, tmp_path):
    model = wide_and_deep(units=(8,))
    model.save(tmp_path / "model.keras")
    loaded = keras.models.load_model(tmp_path / "model.keras")
    np.testing.assert_allclose(predict(model, to_inputs(table)), predict(loaded, to_inputs(table)), rtol=1e-5)
