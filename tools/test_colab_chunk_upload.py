#!/usr/bin/env python3
import base64
import hashlib
import os
import tempfile
import unittest

from tools.colab_chunk_upload import upload_file_chunks


class FakeClient:
    def __init__(self, fail_chunk=None):
        self.calls = []
        self.fail_chunk = fail_chunk

    def _request(self, method, path, params=None, json_data=None):
        chunk = json_data["chunk"]
        if chunk == self.fail_chunk:
            raise RuntimeError("injected failure")
        self.calls.append((method, path, json_data))

    def chunks(self):
        return [call[2]["chunk"] for call in self.calls]

    def assembled(self):
        return b"".join(base64.b64decode(call[2]["content"]) for call in self.calls)


class ChunkUploadTest(unittest.TestCase):
    def roundtrip(self, payload, chunk_size):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "payload.bin")
            with open(path, "wb") as handle:
                handle.write(payload)
            client = FakeClient()
            result = upload_file_chunks(client, path, "/content/payload.bin", chunk_size)
            self.assertEqual(client.assembled(), payload)
            self.assertEqual(result["bytes"], len(payload))
            self.assertEqual(result["chunks"], len(client.calls))
            self.assertEqual(result["chunk_size"], chunk_size)
            self.assertEqual(result["sha256"], hashlib.sha256(payload).hexdigest())
            for method, path, body in client.calls:
                self.assertEqual(method, "PUT")
                self.assertEqual(path, "/content/payload.bin")
                self.assertEqual(body["name"], "payload.bin")
                self.assertEqual(body["path"], "/content/payload.bin")
                self.assertEqual(body["type"], "file")
                self.assertEqual(body["format"], "base64")
            return client.chunks()

    def test_single_chunk_uses_one(self):
        for size in (0, 1, 7, 8):
            with self.subTest(size=size):
                self.assertEqual(self.roundtrip(b"x" * size, 8), [1])

    def test_multiple_chunks_mark_final_minus_one(self):
        self.assertEqual(self.roundtrip(b"x" * 9, 8), [1, -1])
        self.assertEqual(self.roundtrip(b"x" * 16, 8), [1, -1])
        self.assertEqual(self.roundtrip(b"x" * 17, 8), [1, 2, -1])
        self.assertEqual(self.roundtrip(b"x" * 24, 8), [1, 2, -1])
        self.assertEqual(self.roundtrip(b"x" * 25, 8), [1, 2, 3, -1])

    def test_binary_roundtrip(self):
        payload = bytes(range(256)) * 3
        self.assertEqual(self.roundtrip(payload, 256), [1, 2, -1])

    def test_failure_aborts_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "payload.bin")
            with open(path, "wb") as handle:
                handle.write(b"x" * 24)
            client = FakeClient(fail_chunk=1)
            with self.assertRaisesRegex(RuntimeError, "chunk 1 upload failed"):
                upload_file_chunks(client, path, "/content/payload.bin", 8)
            self.assertEqual(len(client.calls), 0)

    def test_invalid_chunk_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "payload.bin")
            open(path, "wb").close()
            with self.assertRaises(ValueError):
                upload_file_chunks(FakeClient(), path, "/content/payload.bin", 0)


if __name__ == "__main__":
    unittest.main()
