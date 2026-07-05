from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib

HASH_SUFFIX = ".sha256"
_READ_CHUNK = 8192


def compute_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in fixed-size chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_READ_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model_with_hash(model: Any, path: Path) -> Path:
    """Serialize a model with joblib and write its SHA-256 digest alongside.

    Args:
        model: fitted estimator to persist.
        path: destination .pkl path; the digest is written to ``path`` + '.sha256'.

    Returns:
        The path of the written digest file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    digest_path = path.with_name(path.name + HASH_SUFFIX)
    digest_path.write_text(compute_sha256(path) + "\n", encoding="utf-8")
    return digest_path


def load_verified_model(path: Path) -> Any:
    """Load a joblib model only after its SHA-256 matches the stored digest.

    Deserializing a pickle can execute arbitrary code, so file integrity is
    verified against the committed digest before loading. This mirrors the
    hash-verified model loading pattern used across the project.

    Args:
        path: the .pkl model path; its digest must exist at ``path`` + '.sha256'.

    Returns:
        The deserialized model.

    Raises:
        FileNotFoundError: if the model or its digest file is missing.
        ValueError: if the computed digest does not match the stored one.
    """
    digest_path = path.with_name(path.name + HASH_SUFFIX)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    if not digest_path.exists():
        raise FileNotFoundError(f"Model digest not found: {digest_path}")
    expected = digest_path.read_text(encoding="utf-8").strip()
    actual = compute_sha256(path)
    if actual != expected:
        raise ValueError(f"Model hash mismatch for {path}: expected {expected}, got {actual}")
    return joblib.load(path)
