"""Concatenate uploaded Raw-LM tarball parts with size/SHA verification."""

import argparse
import hashlib
import os
import re
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument("--parts", nargs="+", required=True)
    args = parser.parse_args(argv)
    temporary = None
    try:
        if args.size <= 0 or not re.fullmatch(r"[0-9a-f]{64}", args.sha256):
            raise RuntimeError("invalid expected size or SHA-256")
        if not os.path.isabs(args.output) or os.path.lexists(args.output):
            raise RuntimeError("output must be an absent absolute path")
        root = os.path.dirname(os.path.realpath(args.output))
        if len(set(args.parts)) != len(args.parts) or not args.parts:
            raise RuntimeError("parts must be nonempty and unique")
        for part in args.parts:
            if not os.path.isabs(part) or os.path.dirname(os.path.realpath(part)) != root \
                    or not os.path.isfile(part) or os.path.islink(part):
                raise RuntimeError(f"unsafe or missing part: {part}")
        temporary = f"{args.output}.assembling-{os.getpid()}"
        if os.path.lexists(temporary):
            raise RuntimeError("temporary assembly path already exists")
        digest = hashlib.sha256()
        total = 0
        with open(temporary, "xb") as output:
            for part in args.parts:
                with open(part, "rb") as handle:
                    while True:
                        block = handle.read(8 * 1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                        digest.update(block)
                        total += len(block)
        actual_sha = digest.hexdigest()
        if total != args.size or actual_sha != args.sha256:
            raise RuntimeError(
                f"assembled identity mismatch: size={total} sha256={actual_sha}")
        os.replace(temporary, args.output)
        temporary = None
        for part in args.parts:
            os.remove(part)
        print(f"REMOTE_TARBALL_ASSEMBLY_PASS chunks={len(args.parts)} "
              f"bytes={total} sha256={actual_sha}", flush=True)
        print(f"REMOTE_TARBALL_PART_CLEANUP_PASS chunks={len(args.parts)}", flush=True)
        return 0
    except (OSError, RuntimeError) as error:
        if temporary is not None:
            try:
                os.remove(temporary)
            except FileNotFoundError:
                pass
        print(f"REMOTE_TARBALL_ASSEMBLY_ERROR: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
