import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import joblib

logger = logging.getLogger(__name__)

# Default directory for saved models
MODELS_DIR = Path(__file__).resolve().parents[2] / "data" / "models"


def _ensure_models_dir() -> Path:
    """Ensure the models directory exists and return the path."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR


def _version_tag(version: Optional[str] = None) -> str:
    """Return a version tag. Defaults to current YYYY-MM."""
    if version:
        return version
    return datetime.now().strftime("%Y-%m")


def save_model(
    model: Any,
    name: str,
    metadata: Optional[dict] = None,
) -> Path:
    """Save a model to disk with associated metadata.

    The model is saved as a joblib file at:
        data/models/{name}_{YYYY-MM}.joblib

    Metadata is saved as a JSON sidecar file at:
        data/models/{name}_{YYYY-MM}_meta.json

    Args:
        model: The model object to persist (must be joblib-serializable).
        name: Logical model name (e.g. "xgboost_ml").
        metadata: Optional dict of extra metadata. The following keys are
            automatically added/overwritten: name, version, timestamp.

    Returns:
        Path to the saved .joblib file.
    """
    models_dir = _ensure_models_dir()
    version = _version_tag()

    model_filename = f"{name}_{version}.joblib"
    meta_filename = f"{name}_{version}_meta.json"

    model_path = models_dir / model_filename
    meta_path = models_dir / meta_filename

    # Save model
    joblib.dump(model, model_path)
    logger.info("Model saved to %s", model_path)

    # Build metadata
    meta = metadata.copy() if metadata else {}
    meta.update(
        {
            "name": name,
            "version": version,
            "timestamp": datetime.now().isoformat(),
            "model_file": model_filename,
        }
    )

    # Ensure metadata values are JSON-serializable
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    logger.info("Metadata saved to %s", meta_path)

    return model_path


def load_model(name: str, version: Optional[str] = None) -> Any:
    """Load a saved model from disk.

    Args:
        name: Logical model name (e.g. "xgboost_ml").
        version: Optional version tag (e.g. "2026-02"). If None, loads
            the latest version available.

    Returns:
        The deserialized model object, or None if not found.
    """
    models_dir = _ensure_models_dir()

    if version:
        model_path = models_dir / f"{name}_{version}.joblib"
        if model_path.exists():
            model = joblib.load(model_path)
            logger.info("Loaded model from %s", model_path)
            return model
        else:
            logger.warning("Model file not found: %s", model_path)
            return None

    # Find latest version
    latest_version = get_latest_version(name)
    if latest_version is None:
        logger.info("No saved model found for '%s'.", name)
        return None

    model_path = models_dir / f"{name}_{latest_version}.joblib"
    model = joblib.load(model_path)
    logger.info("Loaded latest model from %s", model_path)
    return model


def list_models() -> list[dict]:
    """List all saved models with their metadata.

    Returns:
        List of dicts, each containing model metadata. If the metadata
        sidecar is missing, a minimal dict with name, version, and path
        is returned.
    """
    models_dir = _ensure_models_dir()
    result = []

    for joblib_path in sorted(models_dir.glob("*.joblib")):
        stem = joblib_path.stem  # e.g. "xgboost_ml_2026-02"
        meta_path = models_dir / f"{stem}_meta.json"

        if meta_path.exists():
            with open(meta_path, "r") as f:
                meta = json.load(f)
        else:
            # Extract name and version from filename
            parts = stem.rsplit("_", 2)
            if len(parts) >= 2:
                # Handle names like "xgboost_ml_2026-02" -> name="xgboost_ml", version="2026-02"
                version_candidate = parts[-1]
                model_name = stem[: -(len(version_candidate) + 1)]
            else:
                model_name = stem
                version_candidate = "unknown"

            meta = {
                "name": model_name,
                "version": version_candidate,
                "model_file": joblib_path.name,
            }

        meta["path"] = str(joblib_path)
        result.append(meta)

    return result


def get_latest_version(name: str) -> Optional[str]:
    """Return the latest version tag for a given model name.

    Scans data/models/ for files matching {name}_*.joblib and returns
    the version string from the most recent one (sorted lexicographically,
    which works correctly for YYYY-MM format).

    Args:
        name: Logical model name (e.g. "xgboost_ml").

    Returns:
        Version string (e.g. "2026-02") or None if no model found.
    """
    models_dir = _ensure_models_dir()

    pattern = f"{name}_*.joblib"
    matching = sorted(models_dir.glob(pattern))

    if not matching:
        return None

    # Extract version from the latest (last sorted) filename
    latest_stem = matching[-1].stem  # e.g. "xgboost_ml_2026-02"
    # Remove the name prefix and underscore to get the version
    prefix = f"{name}_"
    if latest_stem.startswith(prefix):
        version = latest_stem[len(prefix) :]
        return version

    return None
