# Aircraft Damage Classification with Keras

An aircraft-surface image classification project that distinguishes `crack` from
`dent` damage using VGG16 transfer learning. The repository includes the original
exploratory notebook, a balanced 446-image dataset, and reusable Python helpers for
dataset auditing, model construction, prediction, and complete test-set evaluation.

## Repository structure

```text
.
|-- aircraft_damage/
|   |-- data.py                  # Dataset structure/count/integrity validation
|   |-- modeling.py              # Keras datasets, VGG16 model, prediction/evaluation
|   `-- __main__.py              # Dataset-audit command line interface
|-- tests/                       # Fast unit and repository smoke tests
|-- aircraft_damage_dataset_v1/
|   |-- train/
|   |-- valid/
|   `-- test/
|-- main_notebook.ipynb          # Original training and visualization workflow
|-- pyproject.toml               # Package and optional dependency groups
`-- requirements*.txt            # Lightweight and deep-learning environments
```

Each dataset split contains `crack` and `dent` directories. The committed counts
are:

| Split | Crack | Dent | Total |
| --- | ---: | ---: | ---: |
| Train | 150 | 150 | 300 |
| Validation | 48 | 48 | 96 |
| Test | 25 | 25 | 50 |
| **Total** | **223** | **223** | **446** |

## Installation

Python 3.10-3.13 is required for the complete TensorFlow workflow. Dataset auditing
and the fast tests use only NumPy and Pillow and can also run directly from source
on Python 3.14:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

Install the larger TensorFlow/Keras and notebook dependencies only when building or
training the model:

```bash
pip install -e ".[deep-learning,notebook]"
```

Equivalent `requirements-dev.txt` and `requirements-deep-learning.txt` files are
provided for requirements-based environments.

TensorFlow does not currently publish a compatible wheel for Python 3.14. Use a
Python 3.10-3.13 environment when installing the deep-learning dependency group.

## Audit the dataset

Validate the directory structure, expected classes, counts, and every image file
without loading TensorFlow:

```bash
python -m aircraft_damage aircraft_damage_dataset_v1 --verify-images
```

The command prints a JSON summary and exits with a clear error for missing splits,
inconsistent classes, empty classes, or unreadable images.

## Build the reusable model workflow

```python
from aircraft_damage import (
    ModelConfig,
    build_vgg16_classifier,
    evaluate_classifier,
    make_image_datasets,
)

config = ModelConfig(batch_size=32, dense_units=256, dropout=0.3)
datasets = make_image_datasets("aircraft_damage_dataset_v1", config)
model = build_vgg16_classifier(config)

history = model.fit(
    datasets["train"],
    validation_data=datasets["valid"],
    epochs=5,
)
metrics = evaluate_classifier(model, datasets["test"])
print(metrics)
```

The reusable model uses ImageNet VGG16 preprocessing and global average pooling.
Compared with flattening the full VGG16 feature map, pooling greatly reduces the
number of trainable parameters in the classification head.

## Evaluation correctness

The original notebook evaluates with:

```python
steps = test_generator.samples // test_generator.batch_size
```

With 50 test images and a batch size of 32, that floor division evaluates only the
first 32 images. Its displayed `78.12%` accuracy therefore is not a complete
test-set result. `evaluate_classifier()` deliberately omits a `steps` limit so
Keras consumes the partial final batch and evaluates all 50 images.

## Testing

```bash
pytest
pytest --cov=aircraft_damage --cov-report=term-missing
```

The fast suite checks configuration validation, probability conversion, full-data
evaluation behavior, notebook JSON validity, exact split/class counts, and the
readability of all 446 JPEG files. It does not install TensorFlow, download VGG16
weights, or train a neural network.

## Reproducibility notes

- Keep the test split untouched until final evaluation.
- Use a fixed seed for dataset shuffling and model initialization.
- Treat the notebook's stored metrics as historical output, not as a newly
  reproduced benchmark.
- Training results can vary across TensorFlow versions, hardware, and GPU kernels.

## Author

Created by [Danilo Arruda, PhD](https://github.com/daniloarruda13).
