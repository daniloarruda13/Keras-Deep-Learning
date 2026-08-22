"""Fast tests for model configuration, predictions, and full evaluation."""

import numpy as np
import pytest

from aircraft_damage import ModelConfig, classify_probabilities, evaluate_classifier


@pytest.mark.parametrize(
    "arguments",
    [
        {"image_size": (0, 224)},
        {"batch_size": 0},
        {"dense_units": -1},
        {"dropout": 1.0},
        {"learning_rate": 0},
    ],
)
def test_model_config_rejects_invalid_values(arguments):
    with pytest.raises(ValueError):
        ModelConfig(**arguments)


def test_classify_probabilities_uses_inclusive_threshold_and_flattens():
    result = classify_probabilities([[0.1], [0.5], [0.9]])

    np.testing.assert_array_equal(result, [0, 1, 1])


def test_classify_probabilities_rejects_values_outside_probability_range():
    with pytest.raises(ValueError, match="between 0 and 1"):
        classify_probabilities([1.2])


class FakeModel:
    def __init__(self):
        self.calls = []

    def evaluate(self, dataset, **kwargs):
        self.calls.append((dataset, kwargs))
        return {"loss": np.float32(0.25), "accuracy": np.float32(0.75)}


def test_evaluate_classifier_does_not_limit_dataset_steps():
    model = FakeModel()
    dataset = object()

    metrics = evaluate_classifier(model, dataset)

    assert metrics == {"loss": 0.25, "accuracy": 0.75}
    assert model.calls == [(dataset, {"return_dict": True, "verbose": 0})]


def test_evaluate_classifier_requires_metric_mapping():
    class InvalidModel:
        def evaluate(self, dataset, **kwargs):
            return [0.25, 0.75]

    with pytest.raises(TypeError, match="must return a dictionary"):
        evaluate_classifier(InvalidModel(), object())

