#!/usr/bin/env python3
"""
fetch_checkpoint.py — Download a checkpoint from the m5-checkpoints Modal
Volume to local disk, using the Modal SDK (no GPU needed).

Usage:
    python3 fetch_checkpoint.py --local ./checkpoint.bin
    python3 fetch_checkpoint.py --local ./ckpt.bin --remote RUN_TAG/checkpoint.bin
    python3 fetch_checkpoint.py --list
    python3 fetch_checkpoint.py --local ./ckpt.bin --volume m5-checkpoints

The script reads the file inside a small ephemeral Modal function that has
the volume mounted, returns the bytes together with the remote-computed size
and sha256, writes them locally, and verifies the local file matches exactly
(no truncation). If the system python3 lacks the `modal` package, the script
re-execs itself with the Modal CLI's bundled python (uv tool environment).

Checkpoint format (src/model.cu ::save): raw little-endian float32 weights,
num_params * 4 bytes, no header. Default config (vocab=162, d_model=128,
n_layers=4, d_ff=512, k_max=8) => 1,071,488 params => 4,285,952 bytes.
"""

import argparse
import os
import sys

DEFAULT_VOLUME = "m5-checkpoints"
VOLUME_MOUNT = "/mnt/checkpoints"


def _bootstrap_modal():
    """Import modal, re-execing with the Modal CLI's python if necessary."""
    try:
        import modal  # noqa: F401
        return
    except ImportError:
        pass
    candidates = [
        os.path.expanduser("~/.local/share/uv/tools/modal/bin/python"),
        os.path.expanduser("~/.local/pipx/venvs/modal/bin/python"),
    ]
    for cand in candidates:
        if os.path.exists(cand) and os.path.abspath(cand) != os.path.abspath(sys.executable):
            print(f"[fetch_checkpoint] re-execing with {cand} (modal SDK)",
                  flush=True)
            os.execv(cand, [cand, os.path.abspath(__file__)] + sys.argv[1:])
    print("error: modal SDK not importable. Install it (pip install modal) "
          "or run with the Modal CLI's python.", file=sys.stderr)
    sys.exit(2)


_bootstrap_modal()

import hashlib  # noqa: E402

import modal  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Fetch a checkpoint from a Modal Volume via the Modal SDK")
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--remote", default="latest/checkpoint.bin",
                        help="path inside the volume (default latest/checkpoint.bin)")
    parser.add_argument("--local", default=None, help="local destination path")
    parser.add_argument("--list", action="store_true",
                        help="list volume contents instead of downloading")
    args = parser.parse_args()

    if not args.list and not args.local:
        parser.error("--local is required unless --list is given")

    app = modal.App("m5-ckpt-fetch")
    volume = modal.Volume.from_name(args.volume, create_if_missing=True)

    @app.function(volumes={VOLUME_MOUNT: volume}, serialized=True)
    def read_remote(remote_path: str):
        import hashlib
        import os
        full = os.path.join(VOLUME_MOUNT, remote_path)
        if not os.path.exists(full):
            return None
        with open(full, "rb") as f:
            data = f.read()
        return {
            "data": data,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    @app.function(volumes={VOLUME_MOUNT: volume}, serialized=True)
    def list_remote():
        import os
        out = []
        for root, _dirs, files in os.walk(VOLUME_MOUNT):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                out.append((os.path.relpath(full, VOLUME_MOUNT),
                            os.path.getsize(full)))
        return sorted(out)

    with app.run():
        if args.list:
            entries = list_remote.remote()
            if not entries:
                print(f"(volume {args.volume} is empty)")
            for rel, size in entries:
                print(f"{size:>12}  {rel}")
            return

        result = read_remote.remote(args.remote)
        if result is None:
            print(f"error: {args.remote} not found in volume {args.volume}",
                  file=sys.stderr)
            sys.exit(1)

        dest_dir = os.path.dirname(os.path.abspath(args.local))
        os.makedirs(dest_dir, exist_ok=True)
        with open(args.local, "wb") as f:
            f.write(result["data"])

        with open(args.local, "rb") as f:
            local_data = f.read()
        local_size = len(local_data)
        local_sha = hashlib.sha256(local_data).hexdigest()

        print(f"remote: {args.remote} size={result['size']} sha256={result['sha256']}")
        print(f"local:  {args.local} size={local_size} sha256={local_sha}")
        if local_size != result["size"] or local_sha != result["sha256"]:
            print("VERIFY FAILED: local file does not match remote", file=sys.stderr)
            sys.exit(1)
        print(f"VERIFY OK: {args.local} ({local_size} bytes, identical to remote)")


if __name__ == "__main__":
    main()
