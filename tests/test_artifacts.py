from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from backend.artifacts import (
    ArtifactCompatibilityError,
    ArtifactManifestError,
    ArtifactVerificationError,
    get_artifact_path,
    require_artifact,
    require_feature_count,
    verify_artifacts,
)


def _entry(
    artifact_id: str,
    relative_path: str,
    content: bytes,
    required: bool,
) -> dict[str, object]:
    return {
        "id": artifact_id,
        "path": relative_path,
        "kind": "test",
        "required": required,
        "size_bytes": len(content),
        "git_tracking": "tracked",
        "role": "Test artifact",
        "produced_by": None,
        "consumed_by": None,
        "architecture": None,
        "feature_schema": None,
        "version": None,
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def _write_manifest(path: Path, artifacts: list[dict[str, object]]) -> None:
    path.write_text(
        json.dumps({"schema_version": 1, "artifacts": artifacts}),
        encoding="utf-8",
    )


def test_artifact_verifier_detects_missing_required_and_optional_files(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.json"
    _write_manifest(
        manifest,
        [
            _entry("required-model", "models/required.bin", b"model", True),
            _entry("optional-model", "models/optional.bin", b"optional", False),
        ],
    )

    report = verify_artifacts(manifest, tmp_path)

    assert report["ready"] is False
    assert report["required_failures"] == ["required-model"]
    assert report["optional_issues"] == ["optional-model"]


def test_artifact_verifier_detects_checksum_mismatch(tmp_path: Path) -> None:
    artifact_root = tmp_path / "root"
    artifact_path = artifact_root / "models" / "model.bin"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_bytes(b"modified")
    manifest = tmp_path / "manifest.json"
    _write_manifest(
        manifest,
        [_entry("model", "models/model.bin", b"expected", True)],
    )

    report = verify_artifacts(manifest, artifact_root)

    assert report["ready"] is False
    assert report["artifacts"][0]["status"] == "mismatch"


def test_artifact_verifier_accepts_matching_hash_and_skips_optional_in_readiness(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "root"
    artifact_path = artifact_root / "required.bin"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_bytes(b"expected")
    manifest = tmp_path / "manifest.json"
    _write_manifest(
        manifest,
        [
            _entry("required", "required.bin", b"expected", True),
            _entry("optional", "optional.bin", b"optional", False),
        ],
    )

    report = verify_artifacts(manifest, artifact_root, required_only=True)

    assert report["ready"] is True
    assert [item["id"] for item in report["artifacts"]] == ["required"]


@pytest.mark.parametrize(
    "relative_path",
    ["../outside.bin", "C:/outside.bin", ""],
)
def test_manifest_rejects_paths_outside_artifact_root(
    tmp_path: Path,
    relative_path: str,
) -> None:
    manifest = tmp_path / "manifest.json"
    _write_manifest(
        manifest,
        [_entry("unsafe", relative_path, b"expected", True)],
    )

    with pytest.raises(ArtifactManifestError):
        verify_artifacts(manifest, tmp_path)


def test_manifest_rejects_duplicate_ids(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    entry = _entry("duplicate", "one.bin", b"one", True)
    _write_manifest(manifest, [entry, entry])

    with pytest.raises(ArtifactManifestError, match="duplicate id"):
        verify_artifacts(manifest, tmp_path)


def test_configured_artifact_root_is_used_and_contained(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("THREATMIND_ARTIFACT_ROOT", str(tmp_path))

    assert get_artifact_path("models/model.pt") == tmp_path / "models" / "model.pt"
    with pytest.raises(ArtifactManifestError):
        get_artifact_path("../outside.pt")


def test_required_artifact_load_guard_rejects_missing_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("THREATMIND_ARTIFACT_ROOT", str(tmp_path))

    with pytest.raises(ArtifactVerificationError, match="lstm_world_model"):
        require_artifact("lstm_world_model")


def test_artifact_feature_contract_rejects_incompatible_dimensions() -> None:
    require_feature_count("model", 26, 26)

    with pytest.raises(ArtifactCompatibilityError, match="expected 26 features, found 25"):
        require_feature_count("model", 25, 26)
