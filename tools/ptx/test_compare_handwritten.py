"""Exercise the strict comparison using a simulated compiler and assembler."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import compare_handwritten as check
import ptx


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.cuda = self.root / "repo/src/Cuda"
        self.source = self.root / "repo/tools/candidates"
        self.source.mkdir(parents=True)
        (self.source / "example.cu").touch()
        (self.cuda / "Ptx").mkdir(parents=True)
        self.original = self.cuda / "Ptx/example.ptx"
        self.expected = b".version 7.0\n.target sm_80\n.visible .entry run(.param .u32 n) { ret; }\n"
        self.original.write_bytes(self.expected)

    def run_check(self, emitted, output):
        def compile_or_assemble(command, **kwargs):
            if command[0] == "nvcc":
                Path(command[-1]).write_bytes(emitted)
            else:
                self.assertEqual(command[0], "ptxas")

        with (patch.multiple(ptx, CUDA=self.cuda, HANDWRITTEN={"example.ptx": "80"}),
              patch.object(check, "SOURCES", self.source),
              patch.object(check.subprocess, "run", side_effect=compile_or_assemble),
              patch.object(sys, "argv", ["compare_handwritten", str(output)]),
              contextlib.redirect_stdout(io.StringIO())):
            return check.main()

    def test_only_identical_bytes_pass(self):
        for i, data in enumerate((self.expected, self.expected + b"\n", b"// generated\n" + self.expected,
                                  self.expected.replace(b"ret;", b"exit;"))):
            with self.subTest(i=i):
                output = self.root / str(i)
                self.assertEqual(self.run_check(data, output), 0 if i == 0 else 1)
                row, = json.loads((output / "comparison.json").read_text())
                self.assertEqual(row["entries"], row["compiled_entries"])
                self.assertEqual(row["exact"], i == 0)
                self.assertEqual(self.original.read_bytes(), self.expected)

    def test_incomplete_source_inventory_fails(self):
        (self.source / "example.cu").unlink()
        with self.assertRaises(ValueError):
            self.run_check(self.expected, self.root / "empty")

    def test_never_overwrite_existing_outputs_or_release_tree(self):
        with self.assertRaises(FileExistsError):
            self.run_check(self.expected, self.root)
        with self.assertRaises(ValueError):
            self.run_check(self.expected, self.cuda / "generated")


if __name__ == "__main__":
    unittest.main()
