"""Optional Keras smoke test; skipped when no supported backend is installed."""

import importlib.util
import os

import numpy as np
import pytest


if importlib.util.find_spec("tensorflow") is not None:
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
elif importlib.util.find_spec("jax") is not None:
    os.environ.setdefault("KERAS_BACKEND", "jax")
else:
    pytest.skip("No Keras backend is installed", allow_module_level=True)

pytest.importorskip("keras")

from aircraft_damage import ModelConfig, build_vgg16_classifier


def test_vgg16_factory_builds_frozen_model_and_runs_synthetic_forward_pass():
    config = ModelConfig(image_size=(32, 32), batch_size=1, dense_units=8)

    model = build_vgg16_classifier(config, weights=None)
    output = np.asarray(model(np.zeros((1, 32, 32, 3), dtype="float32")))

    assert output.shape == (1, 1)
    assert np.isfinite(output).all()
    assert model.get_layer("vgg16").trainable is False
