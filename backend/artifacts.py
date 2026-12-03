from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).with_name("artifact_manifest.json")
ARTIFACT_ROOT_ENV = "THREATMIND_ARTIFACT_ROOT"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")


class ArtifactError(RuntimeError):
    """Base error for artifact configuration and integrity failures."""


class ArtifactManifestError(ArtifactError):
    """Raised when the artifact manifest or a configured path is invalid."""


class ArtifactVerificationError(ArtifactError):
    """Raised when a requested artifact is missing or fails integrity checks."""


class ArtifactCompatibilityError(ArtifactError):
    """Raised when a verified artifact does not match the runtime contract."""


def require_feature_count(
    artifact_id: str,
    actual_count: int | None,
    expected_count: int,
) -> None:
    if actual_count != expected_count:
        raise ArtifactCompatibilityError(
            f"Artifact '{artifact_id}' is incompatible: expected "
            f"{expected_count} features, found {actual_count!r}."
        )


def get_artifact_root(root: str | Path | None = None) -> Path:
    configured_root = root or os.getenv(ARTIFACT_ROOT_ENV) or PROJECT_ROOT
    return Path(configured_root).expanduser().resolve()


def get_artifact_path(relative_path: str | Path) -> Path:
    path = PurePosixPath(str(relative_path).replace("\\", "/"))
    if (
        path.is_absolute()
        or _WINDOWS_DRIVE_RE.match(str(path))
        or not path.parts
        or ".." in path.parts
    ):
        raise ArtifactManifestError(
            f"Artifact path must be relative to the configured artifact root: "
            f"{relative_path!s}."
        )
    root = get_artifact_root()
    resolved = (root / Path(*path.parts)).resolve()
    if not resolved.is_relative_to(root):
        raise ArtifactManifestError(
            f"Artifact path resolves outside the configured artifact root: "
            f"{relative_path!s}."
        )
    return resolved


def _read_manifest(manifest_path: str | Path | None) -> list[dict[str, Any]]:
    source = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ArtifactManifestError(
            f"Unable to read artifact manifest at {source}: {exc}."
        ) from exc
    except json.JSONDecodeError as exc:
        raise ArtifactManifestError(
            f"Artifact manifest at {source} is not valid JSON: {exc}."
        ) from exc

    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ArtifactManifestError(
            f"Artifact manifest at {source} must use schema_version 1."
        )
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list):
        raise ArtifactManifestError(
            f"Artifact manifest at {source} must contain an 'artifacts' list."
        )

    ids: set[str] = set()
    for index, artifact in enumerate(artifacts):
        prefix = f"Artifact manifest entry {index}"
        if not isinstance(artifact, dict):
            raise ArtifactManifestError(f"{prefix} must be an object.")
        artifact_id = artifact.get("id")
        artifact_path = artifact.get("path")
        digest = artifact.get("sha256")
        required = artifact.get("required")
        size_bytes = artifact.get("size_bytes")
        git_tracking = artifact.get("git_tracking")
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise ArtifactManifestError(f"{prefix} requires a non-empty 'id'.")
        if artifact_id in ids:
            raise ArtifactManifestError(
                f"Artifact manifest contains duplicate id '{artifact_id}'."
            )
        ids.add(artifact_id)
        if not isinstance(artifact_path, str) or not artifact_path.strip():
            raise ArtifactManifestError(
                f"Artifact '{artifact_id}' requires a non-empty 'path'."
            )
        if not isinstance(required, bool):
            raise ArtifactManifestError(
                f"Artifact '{artifact_id}' requires a boolean 'required' value."
            )
        if (
            not isinstance(size_bytes, int)
            or isinstance(size_bytes, bool)
            or size_bytes < 1
        ):
            raise ArtifactManifestError(
                f"Artifact '{artifact_id}' requires a positive integer 'size_bytes'."
            )
        if git_tracking not in {"tracked", "ignored", "untracked"}:
            raise ArtifactManifestError(
                f"Artifact '{artifact_id}' requires valid git_tracking metadata."
            )
        for field in ("kind", "role"):
            if not isinstance(artifact.get(field), str) or not artifact[field].strip():
                raise ArtifactManifestError(
                    f"Artifact '{artifact_id}' requires a non-empty '{field}'."
                )
        for field in (
            "produced_by",
            "consumed_by",
            "architecture",
            "feature_schema",
            "version",
        ):
            if artifact.get(field) is not None and not isinstance(
                artifact[field], str
            ):
                raise ArtifactManifestError(
                    f"Artifact '{artifact_id}' field '{field}' must be a string or null."
                )
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise ArtifactManifestError(
                f"Artifact '{artifact_id}' requires a lowercase SHA-256 digest."
            )
        rel_path = PurePosixPath(artifact_path.replace("\\", "/"))
        if (
            rel_path.is_absolute()
            or _WINDOWS_DRIVE_RE.match(artifact_path)
            or ".." in rel_path.parts
        ):
            raise ArtifactManifestError(
                f"Artifact '{artifact_id}' path must stay within the artifact root."
            )

    return artifacts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact_file:
        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifacts(
    manifest_path: str | Path | None = None,
    root: str | Path | None = None,
    artifact_ids: set[str] | None = None,
    required_only: bool = False,
) -> dict[str, Any]:
    artifacts = _read_manifest(manifest_path)
    if artifact_ids is not None:
        known_ids = {artifact["id"] for artifact in artifacts}
        unknown_ids = artifact_ids - known_ids
        if unknown_ids:
            raise ArtifactManifestError(
                "Unknown artifact id(s): " + ", ".join(sorted(unknown_ids)) + "."
            )
        artifacts = [
            artifact for artifact in artifacts if artifact["id"] in artifact_ids
        ]
    if required_only:
        artifacts = [artifact for artifact in artifacts if artifact["required"]]

    artifact_root = get_artifact_root(root)
    results: list[dict[str, Any]] = []
    for artifact in artifacts:
        artifact_id = artifact["id"]
        relative_path = PurePosixPath(artifact["path"].replace("\\", "/"))
        path = (artifact_root / Path(*relative_path.parts)).resolve()
        try:
            path.relative_to(artifact_root)
        except ValueError as exc:
            raise ArtifactManifestError(
                f"Artifact '{artifact_id}' resolves outside the configured root."
            ) from exc

        result = {
            "id": artifact_id,
            "path": artifact["path"],
            "required": artifact["required"],
            "status": "missing",
            "expected_sha256": artifact["sha256"],
            "expected_size_bytes": artifact["size_bytes"],
            "git_tracking": artifact["git_tracking"],
        }
        if path.is_file():
            try:
                actual_size = path.stat().st_size
            except OSError:
                result["status"] = "unreadable"
            else:
                result["actual_size_bytes"] = actual_size
                if actual_size != artifact["size_bytes"]:
                    result["status"] = "size_mismatch"
                else:
                    try:
                        actual_digest = _sha256(path)
                    except OSError:
                        result["status"] = "unreadable"
                    else:
                        result["actual_sha256"] = actual_digest
                        result["status"] = (
                            "ok" if actual_digest == artifact["sha256"] else "mismatch"
                        )
        results.append(result)

    required_failures = [
        item["id"]
        for item in results
        if item["required"] and item["status"] != "ok"
    ]
    optional_issues = [
        item["id"]
        for item in results
        if not item["required"] and item["status"] != "ok"
    ]
    return {
        "root": str(artifact_root),
        "ready": not required_failures,
        "required_failures": required_failures,
        "optional_issues": optional_issues,
        "artifacts": results,
    }


def require_artifact(artifact_id: str) -> Path:
    report = verify_artifacts(artifact_ids={artifact_id})
    result = report["artifacts"][0]
    if result["status"] != "ok":
        raise ArtifactVerificationError(
            f"Artifact '{artifact_id}' is {result['status']}: "
            f"{result['path']}. Restore the trusted artifact or verify "
            f"{DEFAULT_MANIFEST}."
        )
    return get_artifact_path(result["path"])


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify ThreatMind model and dataset artifact integrity."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser("verify", help="verify artifact files")
    verify_parser.add_argument("--root", help="artifact root (or set THREATMIND_ARTIFACT_ROOT)")
    verify_parser.add_argument("--manifest", help="manifest JSON path")
    args = parser.parse_args(argv)

    try:
        report = verify_artifacts(args.manifest, args.root)
    except ArtifactError as exc:
        print(f"Artifact verification configuration error: {exc}", file=sys.stderr)
        return 2

    for artifact in report["artifacts"]:
        level = "OK" if artifact["status"] == "ok" else (
            "WARN" if not artifact["required"] else "FAIL"
        )
        print(
            f"[{level}] {artifact['id']}: {artifact['status']} "
            f"{artifact.get('actual_size_bytes', artifact['expected_size_bytes'])} bytes "
            f"({artifact['path']}; {artifact['git_tracking']})"
        )
    print(
        "Required artifact readiness: "
        + ("ready" if report["ready"] else "unavailable")
    )
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
