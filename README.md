# Bicycle Traffic in Münster: Neural Networks with Keras

![tests](https://github.com/AT3060/ml-10-bike-traffic-keras/actions/workflows/ci.yml/badge.svg)

How many bicycles pass per hour, given the time, the place and the weather? I trained neural networks on 378,000 hourly counts from nine sites and compared them fairly with simpler models.

![One week in June and the Christmas week, counted and predicted](images/03_weeks_2026.png)

## Results for the test year 2026

Training: 2022 to 2024. Decisions: 2025. No model or setting was chosen with 2026.

| Model | Mean error (bicycles per hour) |
|---|---|
| Linear model (Poisson) | 72 |
| Average per site, weekday and hour | 63 |
| Simple network (Sequential API) | 48 |
| Team of 3 wide & deep networks | **45.8** |
| Gradient boosting | **45.5** |

**The networks and boosting are equally good.** For this table I would use boosting, because it needs less training time. The largest errors happen on days that the calendar does not describe, such as Christmas Eve and Rosenmontag. Better features would help more than a larger network.

A second network sees only the shape of a day (24 numbers) and finds out whether it was a workday, a Saturday or a Sunday: 98 % correct. Logistic regression is almost as good.

## What is inside

* Backpropagation by hand, compared with TensorFlow
* Sequential API and Functional API (wide & deep, embedding for the week of the year)
* Poisson loss for counts, softmax for classes
* Early stopping, learning rate schedule, random search, TensorBoard
* Saved models (`.keras`), tests and CI

## Run it

TensorFlow does not support Python 3.15 yet. [uv](https://docs.astral.sh/uv/) installs Python 3.13 only for this project.

```bash
git clone https://github.com/AT3060/ml-10-bike-traffic-keras.git
cd ml-10-bike-traffic-keras
python -m pip install uv
python -m uv venv --python 3.13 --seed .venv
python -m uv pip install --python .venv -e ".[dev]"
source .venv/Scripts/activate      # Linux and Mac: source .venv/bin/activate
pytest
jupyter notebook notebooks/10_neural_networks_keras.ipynb
```

The table `data/bikes.csv.gz` is part of the repository. `python -m bikes.data` creates it again from the original sources.

## Structure

```
src/bikes/data.py      download, hourly sums, weather, time zones
src/bikes/features.py  calendar and weather features
src/bikes/models.py    Keras models and training
tests/                 11 tests
notebooks/             the analysis, step by step
models/                the three trained networks
```

## Limits

The model uses measured weather, not a forecast. The weather station is at the airport, about 20 km from the city. School holidays and events are not included.

## Sources

* Bicycles: Stadt Münster, [Radverkehr-Zählstellen](https://github.com/od-ms/radverkehr-zaehlstellen), version of 1 January 2027, [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0). Changed: added up to hours, nine sites selected.
* Weather: [Deutscher Wetterdienst](https://opendata.dwd.de/climate_environment/CDC/), station Münster/Osnabrück, CC BY 4.0. Changed: converted to German time, short gaps filled.
* Topics: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (3rd ed.), Chapter 10.

The code is under the MIT License.
