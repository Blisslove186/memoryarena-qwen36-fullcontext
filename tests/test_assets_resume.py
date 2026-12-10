from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deploy import assets


class AssetResumeTests(unittest.TestCase):
    def test_merges_old_prefix_and_new_ranges_against_pinned_digest(self):
        data = b"0123456789abcdefghijklmnopqrstuvwxyz"
        spec = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
        with TemporaryDirectory() as temp, patch.object(assets, "RANGE_SIZE", 10):
            target = Path(temp) / "model.bin"
            target.with_suffix(".bin.part").write_bytes(data[:14])
            prefix, parts = assets.range_plan(target, spec)
            self.assertEqual([p[1:3] for p in parts], [(10, 19), (20, 29), (30, 35)])
            for path, first, last, _ in parts:
                path.write_bytes(data[first : last + 1])
            assets.assemble(target, prefix, parts, spec)
            self.assertEqual(target.read_bytes(), data)
            self.assertFalse(prefix.exists())

    def test_accepts_only_the_requested_range(self):
        spec = {"bytes": 6, "url": "https://example.invalid/blob"}
        with TemporaryDirectory() as temp:
            part = Path(temp) / "2-4"

            def curl(command):
                Path(command[command.index("-o") + 1]).write_bytes(b"cde")
                headers = Path(command[command.index("-D") + 1])
                headers.write_text("HTTP/1.1 206 Partial Content\nContent-Range: bytes 2-4/6\n")
                return subprocess.CompletedProcess(command, 0)

            with patch.object(assets.subprocess, "run", side_effect=curl) as mock:
                assets.download_range(part, 2, 4, spec)
                assets.download_range(part, 2, 4, spec)
            self.assertEqual(part.read_bytes(), b"cde")
            self.assertEqual(mock.call_count, 1)
