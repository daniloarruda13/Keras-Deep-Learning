"""Command-line dataset audit: ``python -m aircraft_damage DATASET``."""

import argparse
import json

from .data import audit_dataset


def main():
    parser = argparse.ArgumentParser(description="Audit an aircraft image dataset.")
    parser.add_argument("dataset", help="Dataset root containing train/valid/test")
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Decode and verify every supported image file.",
    )
    arguments = parser.parse_args()
    audit = audit_dataset(arguments.dataset, verify_images=arguments.verify_images)
    print(json.dumps(audit.as_dict(), indent=2))


if __name__ == "__main__":
    main()

