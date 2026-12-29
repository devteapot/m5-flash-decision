#!/usr/bin/env python3
"""Single-pass chunked upload for large files in a Colab session.

The stock `colab upload` base64-encodes an entire file into one JSON request.
This helper uses the Jupyter contents API's numbered chunks (1..N-1, final -1)
so large checkpoints/tarballs do not exceed the single-request body limit.
Only aggregate sizes and SHA-256 are printed; file content is never logged.
"""

import argparse
import base64
import hashlib
import json
import os
import sys

DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def upload_file_chunks(client, local_path, remote_path, chunk_size=DEFAULT_CHUNK_SIZE):
    """Upload one file in order and return aggregate transfer metadata.

    A single-chunk file uses chunk=1, matching `colab upload`. Multi-chunk
    files use 1..N-1 and mark the last chunk -1 as required by the contents
    API. Any request error aborts immediately; there is no retry loop.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    total_bytes = os.path.getsize(local_path)
    total_chunks = max(1, (total_bytes + chunk_size - 1) // chunk_size)
    filename = remote_path.split("/")[-1]
    sent_bytes = 0

    with open(local_path, "rb") as handle:
        for index in range(1, total_chunks + 1):
            data = handle.read(chunk_size)
            chunk = 1 if total_chunks == 1 else (-1 if index == total_chunks else index)
            payload = {
                "name": filename,
                "path": remote_path,
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(data).decode("ascii"),
                "chunk": chunk,
            }
            try:
                client._request("PUT", remote_path, json_data=payload)
            except Exception as exc:
                raise RuntimeError(f"chunk {chunk} upload failed: {exc}") from exc
            sent_bytes += len(data)
        if handle.read(1):
            raise RuntimeError("chunk plan did not consume the complete file")

    if sent_bytes != total_bytes:
        raise RuntimeError(f"byte count mismatch: sent={sent_bytes} expected={total_bytes}")

    return {
        "bytes": sent_bytes,
        "chunk_size": chunk_size,
        "chunks": total_chunks,
        "sha256": sha256_file(local_path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth", required=True, choices=("adc", "oauth2"))
    parser.add_argument("--session", required=True)
    parser.add_argument("--local-path", required=True)
    parser.add_argument("--remote-path", required=True)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = parser.parse_args(argv)

    # Import lazily so the chunking logic remains unit-testable without the
    # Colab CLI package installed in the host Python.
    from colab_cli.auth import AuthProvider
    from colab_cli.common import state
    from colab_cli.contents import ContentsClient

    state.auth_provider = AuthProvider(args.auth)
    name = state.resolve_session(args.session)
    session = state.get_session(name)
    client = ContentsClient(session)
    result = upload_file_chunks(
        client, args.local_path, args.remote_path, chunk_size=args.chunk_size
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
