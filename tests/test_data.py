"""Tests for image-dataset discovery and validation."""

from pathlib import Path

import pytest
from PIL import Image

from aircraft_damage import DatasetValidationError, audit_dataset


def make_dataset(root, classes=("crack", "dent"), images_per_class=2):
    for split in ("train", "valid", "test"):
        for class_name in classes:
            directory = root / split / class_name
            directory.mkdir(parents=True)
            for index in range(images_per_class):
                Image.new("RGB", (8, 8), color=(index * 20, 0, 0)).save(
                    directory / f"{index}.jpg"
                )


def test_audit_dataset_counts_balanced_splits(tmp_path):
    make_dataset(tmp_path)

    audit = audit_dataset(tmp_path, expected_classes=("crack", "dent"), verify_images=True)

    assert audit.class_names == ("crack", "dent")
    assert audit.split_totals == {"train": 4, "valid": 4, "test": 4}
    assert audit.total_images == 12


def test_audit_dataset_reports_missing_split(tmp_path):
    (tmp_path / "train" / "crack").mkdir(parents=True)

    with pytest.raises(DatasetValidationError, match="Missing dataset split: valid"):
        audit_dataset(tmp_path)


def test_audit_dataset_rejects_inconsistent_classes(tmp_path):
    make_dataset(tmp_path)
    extra = tmp_path / "valid" / "scratch"
    extra.mkdir()
    Image.new("RGB", (8, 8)).save(extra / "image.jpg")

    with pytest.raises(DatasetValidationError, match="do not match"):
        audit_dataset(tmp_path)


def test_audit_dataset_detects_corrupt_image(tmp_path):
    make_dataset(tmp_path)
    corrupt = tmp_path / "train" / "crack" / "broken.jpg"
    corrupt.write_text("not an image", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Unreadable image"):
        audit_dataset(tmp_path, verify_images=True)


def test_audit_dataset_records_unsupported_files(tmp_path):
    make_dataset(tmp_path)
    notes = tmp_path / "test" / "dent" / "notes.txt"
    notes.write_text("metadata", encoding="utf-8")

    audit = audit_dataset(tmp_path)

    assert audit.ignored_files == (notes,)

