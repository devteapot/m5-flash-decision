"""Verify extracted Raw-LM input identity and, optionally, the remote GPU."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys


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


def verify_gpu(required):
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        text=True, capture_output=True, timeout=30, check=False)
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or len(names) != 1 \
            or required.lower() not in names[0].lower():
        raise RuntimeError(f"remote GPU mismatch: required={required!r} visible={names!r}")
    print(f"REMOTE_GPU_VERIFY_PASS name={names[0]}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--require-gpu", default=None)
    args = parser.parse_args(argv)
    try:
        if args.require_gpu:
            verify_gpu(args.require_gpu)
        with open(args.manifest, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict) or not manifest:
            raise RuntimeError("invalid input manifest")
        root = os.path.realpath(".")
        actual = {"rawlm_vocab.json"}
        pack_root = os.path.join(root, "rawlm_pack")
        if not os.path.isdir(pack_root) or os.path.islink(pack_root):
            raise RuntimeError("rawlm_pack is missing or symlinked")
        actual.update(f"rawlm_pack/{name}" for name in os.listdir(pack_root))
        # init.bin is required exactly when pinned by the manifest, and an
        # unexpected extracted init is rejected for from-scratch archives too.
        if "init.bin" in manifest or os.path.lexists(os.path.join(root, "init.bin")):
            actual.add("init.bin")
        if set(manifest) != actual:
            raise RuntimeError("extracted input file set differs from the pinned local manifest")
        total = 0
        for relative in sorted(manifest):
            expected = manifest[relative]
            if not re.fullmatch(
                    r"rawlm_pack/[A-Za-z0-9._-]+|rawlm_vocab\.json|init\.bin", relative):
                raise RuntimeError(f"unsafe input path: {relative}")
            candidate = os.path.join(root, relative)
            path = os.path.realpath(candidate)
            if not path.startswith(root + os.sep) or not os.path.isfile(path) \
                    or os.path.islink(candidate):
                raise RuntimeError(f"unsafe extracted input: {relative}")
            size, sha = file_identity(path)
            if size != expected.get("bytes") or sha != expected.get("sha256") \
                    or not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise RuntimeError(f"extracted input identity mismatch: {relative}")
            total += size
        print(f"REMOTE_INPUT_VERIFY_PASS files={len(manifest)} bytes={total}", flush=True)
        return 0
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError,
            subprocess.SubprocessError) as error:
        print(f"REMOTE_INPUT_VERIFY_ERROR: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
