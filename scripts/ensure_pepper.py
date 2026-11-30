"""Make sure `.env` holds a `SWITCHYARD_KEY_PEPPER`, adding a random one when it is missing.

The pepper is the secret that client key hashes are keyed with (design
section 5.5). This script only ever checks whether the variable is present,
and it never prints the value it writes or anything else from the file.
"""

from __future__ import annotations

import secrets
import sys
from pathlib import Path

NAME = "SWITCHYARD_KEY_PEPPER"


def main(path: Path = Path(".env")) -> int:
    existing = path.read_text() if path.exists() else ""
    present = any(
        line.split("=", 1)[0].strip() == NAME and line.split("=", 1)[1].strip()
        for line in existing.splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    )
    if present:
        print(f"{NAME} is already set in {path}")
        return 0
    created = not path.exists()
    prefix = "" if existing.endswith("\n") or not existing else "\n"
    with path.open("a") as handle:
        handle.write(f"{prefix}{NAME}={secrets.token_urlsafe(32)}\n")
    if created:
        # A new file holds nothing but secrets, so only its owner may read it.
        path.chmod(0o600)
    print(f"added a random {NAME} to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".env")))
