"""Keras model, dataset, prediction, and evaluation helpers.

Keras is imported lazily so dataset audits and unit tests do not require the large
deep-learning runtime.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ModelConfig:
    """Configuration shared by the image datasets and VGG16 classifier."""

    image_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    dense_units: int = 256
    dropout: float = 0.3
    learning_rate: float = 1e-4
    seed: int = 20

    def __post_init__(self):
        if (
            len(self.image_size) != 2
            or any(not isinstance(value, int) or value <= 0 for value in self.image_size)
        ):
            raise ValueError("image_size must contain two positive integers.")
        for name in ("batch_size", "dense_units"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be between 0 (inclusive) and 1 (exclusive).")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero.")


def _keras():
    try:
        import keras
    except ImportError as exc:
        raise RuntimeError(
            "Keras and a configured backend are required for model operations. "
            "Use Python 3.10-3.13 and install the deep-learning dependencies with: "
            "pip install -e '.[deep-learning]'"
        ) from exc
    return keras


def make_image_datasets(root, config=None):
    """Create train/validation/test Keras datasets with consistent class ordering."""
    keras = _keras()
    config = ModelConfig() if config is None else config
    root = Path(root)
    datasets = {}
    class_names = None

    for split in ("train", "valid", "test"):
        dataset = keras.utils.image_dataset_from_directory(
            root / split,
            labels="inferred",
            label_mode="binary",
            class_names=class_names,
            image_size=config.image_size,
            batch_size=config.batch_size,
            shuffle=split == "train",
            seed=config.seed,
        )
        if class_names is None:
            class_names = list(dataset.class_names)
        datasets[split] = dataset
    return datasets


def build_vgg16_classifier(config=None, *, weights="imagenet"):
    """Build a frozen VGG16 binary classifier with a compact pooling head."""
    keras = _keras()
    config = ModelConfig() if config is None else config
    inputs = keras.Input(shape=(*config.image_size, 3), name="image")
    normalized = keras.applications.vgg16.preprocess_input(inputs)
    base = keras.applications.VGG16(
        weights=weights,
        include_top=False,
        input_shape=(*config.image_size, 3),
        pooling="avg",
    )
    base.trainable = False
    features = base(normalized, training=False)
    features = keras.layers.Dense(config.dense_units, activation="relu")(features)
    features = keras.layers.Dropout(config.dropout)(features)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="damage_probability")(
        features
    )
    model = keras.Model(inputs=inputs, outputs=outputs, name="aircraft_damage_vgg16")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def classify_probabilities(probabilities, threshold=0.5):
    """Convert binary probabilities to a flat integer class array."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    values = np.asarray(probabilities, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("probabilities must contain only finite values.")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("probabilities must be between 0 and 1.")
    return (values.reshape(-1) >= threshold).astype(int)


def evaluate_classifier(model, dataset, *, verbose=0):
    """Evaluate every batch in *dataset* and return a metric dictionary.

    No explicit ``steps`` value is supplied, avoiding floor-division bugs that can
    silently omit a partial final batch.
    """
    result = model.evaluate(dataset, return_dict=True, verbose=verbose)
    if not isinstance(result, dict):
        raise TypeError("model.evaluate(..., return_dict=True) must return a dictionary.")
    return {name: float(value) for name, value in result.items()}
