"""Location of the read-only original application, taken from the environment so no local path is stored in the repository."""
import os
from pathlib import Path


def original_ai_root():
    value = os.environ.get("FOULPRAISAL_ORIGINAL_AI")
    if not value:
        raise RuntimeError("Set FOULPRAISAL_ORIGINAL_AI to the ai directory of the read-only original application")
    path = Path(value)
    if not (path / "YOLO26").is_dir():
        raise RuntimeError(f"{path} does not contain YOLO26")
    return path
