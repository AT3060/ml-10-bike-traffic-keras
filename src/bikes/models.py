"""Keras models for the number of bicycles per hour."""

import keras
from keras import layers

from bikes.features import CATEGORIES, NUMBERS


def simple_network(n_inputs, units=(64, 64)):
    """Layers one after the other (Sequential API)."""
    model = keras.Sequential([layers.Input((n_inputs,))])
    for n in units:
        model.add(layers.Dense(n, activation="relu", kernel_initializer="he_normal"))
    # exp() makes sure that the prediction is never negative
    model.add(layers.Dense(1, activation="exponential"))
    return model


def wide_and_deep(units=(64, 64), dropout=0.0):
    """Two paths (Functional API): wide = direct to the output, deep = through the hidden layers."""
    inputs = {name: layers.Input((), name=name, dtype="int32") for name in CATEGORIES}
    inputs["numbers"] = layers.Input((len(NUMBERS),), name="numbers")

    parts = [
        layers.CategoryEncoding(CATEGORIES[name], output_mode="one_hot")(inputs[name])
        for name in ["site_id", "hour", "weekday"]
    ]
    # The network learns 4 numbers for each week, so that similar weeks can be close together
    parts.append(layers.Embedding(CATEGORIES["week"], 4, name="week_embedding")(inputs["week"]))
    wide = layers.Concatenate()([*parts, inputs["numbers"]])

    deep = wide
    for n in units:
        deep = layers.Dense(n, activation="relu", kernel_initializer="he_normal")(deep)
        if dropout:
            deep = layers.Dropout(dropout)(deep)
    output = layers.Dense(1, activation="exponential")(layers.Concatenate()([wide, deep]))
    return keras.Model(inputs, output)


def train(model, data, validation, learning_rate=2e-3, batch_size=1024, epochs=80, callbacks=()):
    """Train with the Poisson loss, which fits to counts, and stop when the validation gets worse."""
    model.compile(keras.optimizers.Adam(learning_rate), loss="poisson", metrics=["mae"])
    helpers = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_mae", patience=2, factor=0.4),
        keras.callbacks.EarlyStopping(monitor="val_mae", patience=6, restore_best_weights=True),
    ]
    return model.fit(
        *data,
        validation_data=validation,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[*helpers, *callbacks],
        verbose=0,
    )


def predict(model, inputs):
    """Return the predictions as a simple list of numbers."""
    return model.predict(inputs, batch_size=8192, verbose=0)[:, 0]
