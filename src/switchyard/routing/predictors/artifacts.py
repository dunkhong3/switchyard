"""Router artifacts on disk, with their manifests, versions and the promoted pointer (design section 11.5).

An artifact lives in `artifacts/routers/<name>/<version>/` as `arrays.npz`,
which holds every learned array, and `manifest.json`, which names the
predictor, its models, its embedder, the taxonomy version and the hash of
its training data. Its full version is `name@vN` plus the SHA-256 of the
manifest. `promoted.json` in the artifacts folder records which version of
each name is live, which is what a spec such as `knn@live` resolves to.
Arrays are loaded with `allow_pickle=False`, so an artifact can never run
code when it is read.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

Arrays = dict[str, npt.NDArray[Any]]
PROMOTED = "promoted.json"


@dataclass
class Manifest:
    name: str
    version: str
    predictor: str
    models: list[str]
    embedder: str
    taxonomy_version: str
    data_sha256: str
    params: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())
    metrics: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2, sort_keys=True) + "\n"


def save(folder: Path, manifest: Manifest, arrays: Arrays) -> str:
    """Write an artifact and return the SHA-256 of its manifest."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "arrays.npz", **arrays)  # type: ignore[arg-type]
    text = manifest.to_json()
    (folder / "manifest.json").write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def load(folder: Path) -> tuple[Manifest, Arrays]:
    raw: dict[str, Any] = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "arrays.npz", allow_pickle=False) as data:
        arrays: Arrays = {k: np.asarray(data[k]) for k in data.files}
    return Manifest(**raw), arrays


def manifest_sha(folder: Path) -> str:
    return hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()


def next_version(root: Path, name: str) -> str:
    found = [
        int(m.group(1)) for p in (root / name).glob("v*") if (m := re.fullmatch(r"v(\d+)", p.name))
    ]
    return f"v{max(found, default=0) + 1}"


def promoted(root: Path) -> dict[str, Any]:
    path = root / PROMOTED
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def promote(root: Path, name: str, version: str, *, reason: str = "") -> None:
    """Make one version of a name live, keeping a record of when and why."""
    data = promoted(root)
    data[name] = {
        "version": version,
        "manifest_sha256": manifest_sha(root / name / version)
        if (root / name / version / "manifest.json").exists()
        else None,
        "promoted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "reason": reason,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / PROMOTED).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def resolve(root: Path, spec: str) -> Path | None:
    """The folder a spec like `knn@v3` or `knn@live` names, or None when it does not exist yet."""
    name, _, version = spec.partition("@")
    if not version or version == "live":
        entry = promoted(root).get(name)
        if entry is None:
            return None
        version = str(entry["version"])
    folder = root / name / version
    found = (folder / "manifest.json").exists() or (folder / "meta.json").exists()
    return folder if found else None


def promote_router(root: Path, name: str, version: str) -> None:
    """Make a predictor the one that the spec `live` resolves to."""
    data = promoted(root)
    data["router"] = {
        "name": name,
        "version": version,
        "promoted_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (root / PROMOTED).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
