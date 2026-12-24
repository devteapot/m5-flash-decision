"""Report SHA-256 identity for Raw-LM checkpoints after a remote run."""

import argparse
import hashlib
import os
import re
import sys

NAME_RE = re.compile(r"checkpoint(?:-best|-step[0-9]+)?\.bin")


def file_identity(path):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", default=".")
    parser.add_argument("--require-best", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = os.path.realpath(args.directory)
        names = sorted(
            name for name in os.listdir(root)
            if name.startswith("checkpoint") and name.endswith(".bin")
        )
        if not names or any(not NAME_RE.fullmatch(name) for name in names):
            raise RuntimeError(f"unexpected checkpoint file set: {names}")
        required = {"checkpoint.bin"}
        if args.require_best:
            required.add("checkpoint-best.bin")
        if not required.issubset(names):
            raise RuntimeError(f"missing required checkpoints: {sorted(required - set(names))}")
        total = 0
        for name in names:
            path = os.path.realpath(os.path.join(root, name))
            if os.path.dirname(path) != root or not os.path.isfile(path) or os.path.islink(path):
                raise RuntimeError(f"unsafe checkpoint path: {name}")
            size, sha = file_identity(path)
            total += size
            print(f"RAWLM_CHECKPOINT_REMOTE name={name} bytes={size} sha256={sha}", flush=True)
        print(f"RAWLM_CHECKPOINT_MANIFEST_PASS files={len(names)} bytes={total}", flush=True)
        return 0
    except (OSError, RuntimeError) as error:
        print(f"RAWLM_CHECKPOINT_MANIFEST_ERROR: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
