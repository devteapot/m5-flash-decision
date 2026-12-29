#!/usr/bin/env python3
"""Print a remote file's SHA-256 via `colab exec --env REMOTE_PATH=... -f`."""

import hashlib
import os


def main():
    remote_path = os.environ.get("REMOTE_PATH")
    if not remote_path:
        raise SystemExit("REMOTE_PATH environment variable is required")
    digest = hashlib.sha256()
    with open(remote_path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
