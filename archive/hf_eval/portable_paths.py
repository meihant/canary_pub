"""Resolve optional library working paths without machine-specific defaults."""
import os
from pathlib import Path


def portable_text(text):
    work = os.environ.get("CANARY_WORK", str(Path.home() / "canary-work"))
    models = os.environ.get("CANARY_MODEL_ROOT", str(Path(work) / "models"))
    return text.replace("__CANARY_WORK__", work).replace("__CANARY_MODEL_ROOT__", models)
