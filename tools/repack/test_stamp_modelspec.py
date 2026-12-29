import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


class SidecarRoundTrip(unittest.TestCase):
    def test_stamp_twice_and_refuse_unreadable_sidecars(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "stt" / "whisper" / "base" / "model.safetensors"
            source.parent.mkdir(parents=True)
            header = json.dumps({"__metadata__": {"vendor.extra": "header", "vendor.a": "fallback"},
                                 "w": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]}}).encode()
            header += b" " * (-len(header) % 8)
            original = struct.pack("<Q", len(header)) + header + b"abc"
            source.write_bytes(original)
            sidecar = source.with_suffix(".swarm.json")
            vendor = {"vendor.a": {"weights": [True, 0.125, None]}, "modelspec.future": "Ω", "hartsy.future": None}
            sidecar.write_text(json.dumps(vendor), encoding="utf-8")
            command = [sys.executable, str(Path(__file__).with_name("stamp_modelspec.py")), "--root", str(root), "--sidecar-only"]
            for _ in range(2):
                subprocess.run(command, check=True, capture_output=True)
                stamped = json.loads(sidecar.read_text(encoding="utf-8"))
                self.assertEqual(stamped["modelspec.architecture"], "whisper_stt")
                self.assertEqual(stamped["vendor.extra"], "header")
                self.assertEqual({key: stamped[key] for key in vendor}, vendor)
            for invalid in (b"{", b"[]", b'{"dup":1,"dup":2}'):
                sidecar.write_bytes(invalid)
                self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
                self.assertEqual(sidecar.read_bytes(), invalid)
            self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
