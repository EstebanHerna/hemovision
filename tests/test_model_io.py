import pytest

from hemovision.utils.model_io import (
    HASH_SUFFIX,
    compute_sha256,
    load_verified_model,
    save_model_with_hash,
)


def test_compute_sha256_is_stable(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"hemovision")
    assert compute_sha256(path) == compute_sha256(path)
    assert len(compute_sha256(path)) == 64


def test_save_writes_model_and_digest(tmp_path):
    model_path = tmp_path / "model.pkl"
    digest_path = save_model_with_hash({"weights": [1, 2, 3]}, model_path)
    assert model_path.exists()
    assert digest_path == model_path.with_name(model_path.name + HASH_SUFFIX)
    assert digest_path.read_text(encoding="utf-8").strip() == compute_sha256(model_path)


def test_roundtrip_returns_equal_object(tmp_path):
    model_path = tmp_path / "model.pkl"
    save_model_with_hash({"a": 1}, model_path)
    assert load_verified_model(model_path) == {"a": 1}


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_verified_model(tmp_path / "absent.pkl")


def test_missing_digest_raises(tmp_path):
    model_path = tmp_path / "model.pkl"
    digest_path = save_model_with_hash({"a": 1}, model_path)
    digest_path.unlink()
    with pytest.raises(FileNotFoundError):
        load_verified_model(model_path)


def test_hash_mismatch_raises(tmp_path):
    model_path = tmp_path / "model.pkl"
    save_model_with_hash({"a": 1}, model_path)
    model_path.write_bytes(model_path.read_bytes() + b"x")
    with pytest.raises(ValueError):
        load_verified_model(model_path)
