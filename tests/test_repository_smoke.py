"""Bounded checks against the committed notebook and image dataset."""

import json
from pathlib import Path

from aircraft_damage import audit_dataset


ROOT = Path(__file__).resolve().parents[1]


def test_notebook_is_valid_json_with_code_cells():
    notebook = json.loads((ROOT / "main_notebook.ipynb").read_text(encoding="utf-8"))

    assert any(cell.get("cell_type") == "code" for cell in notebook["cells"])


def test_all_repository_images_are_readable_and_counts_match():
    audit = audit_dataset(
        ROOT / "aircraft_damage_dataset_v1",
        expected_classes=("crack", "dent"),
        verify_images=True,
    )

    assert audit.counts == {
        "train": {"crack": 150, "dent": 150},
        "valid": {"crack": 48, "dent": 48},
        "test": {"crack": 25, "dent": 25},
    }
    assert audit.total_images == 446

