"""Dataset discovery and image-integrity checks."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = frozenset({".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"})


class DatasetValidationError(ValueError):
    """Raised when an image dataset does not match the expected structure."""


@dataclass(frozen=True)
class DatasetAudit:
    """Summary of image counts by split and class."""

    root: Path
    counts: dict[str, dict[str, int]]
    ignored_files: tuple[Path, ...] = ()

    @property
    def class_names(self):
        first_split = next(iter(self.counts.values()), {})
        return tuple(sorted(first_split))

    @property
    def split_totals(self):
        return {
            split: sum(class_counts.values())
            for split, class_counts in self.counts.items()
        }

    @property
    def total_images(self):
        return sum(self.split_totals.values())

    def as_dict(self):
        """Return a JSON-serializable representation."""
        return {
            "root": str(self.root),
            "classes": list(self.class_names),
            "counts": self.counts,
            "split_totals": self.split_totals,
            "total_images": self.total_images,
            "ignored_files": [str(path) for path in self.ignored_files],
        }


def _verify_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, UnidentifiedImageError) as exc:
        raise DatasetValidationError(f"Unreadable image: {path}") from exc


def audit_dataset(
    root,
    *,
    splits=("train", "valid", "test"),
    expected_classes=None,
    verify_images=False,
):
    """Validate an image-folder dataset and return counts for every split/class."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise DatasetValidationError(f"Dataset directory does not exist: {root}")
    if not splits or len(set(splits)) != len(splits):
        raise DatasetValidationError("splits must contain unique directory names.")

    for split in splits:
        if not (root / split).is_dir():
            raise DatasetValidationError(f"Missing dataset split: {split}")

    expected = set(expected_classes) if expected_classes is not None else None
    discovered_classes = None
    counts = {}
    ignored = []

    for split in splits:
        split_path = root / split
        class_directories = sorted(path for path in split_path.iterdir() if path.is_dir())
        classes = {path.name for path in class_directories}
        if not classes:
            raise DatasetValidationError(f"Split '{split}' contains no class directories.")
        if expected is not None and classes != expected:
            raise DatasetValidationError(
                f"Split '{split}' classes {sorted(classes)} do not match expected "
                f"classes {sorted(expected)}."
            )
        if discovered_classes is None:
            discovered_classes = classes
        elif classes != discovered_classes:
            raise DatasetValidationError(
                f"Split '{split}' classes {sorted(classes)} do not match "
                f"{sorted(discovered_classes)}."
            )

        split_counts = {}
        for class_directory in class_directories:
            images = []
            for path in sorted(class_directory.rglob("*")):
                if not path.is_file():
                    continue
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    ignored.append(path)
                    continue
                if verify_images:
                    _verify_image(path)
                images.append(path)
            if not images:
                raise DatasetValidationError(
                    f"Class '{class_directory.name}' in split '{split}' has no images."
                )
            split_counts[class_directory.name] = len(images)
        counts[split] = split_counts

    return DatasetAudit(root=root, counts=counts, ignored_files=tuple(ignored))
