"""Regression tests for PTX staging. Requires the .NET SDK. No CUDA runtime or compiler required."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import ptx


class StagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.stage = self.work / "stage"
        self.output = self.work / "output"
        self.package = self.work / "test.nupkg"
        self.cuda = self.work / "CUDA"
        domain = self.cuda / "Kernels/test"
        domain.mkdir(parents=True)
        (self.cuda / "Ptx").mkdir()
        (domain.parent / "build_common.sh").write_bytes((ptx.CUDA / "Kernels/build_common.sh").read_bytes())
        (domain / "build.sh").write_text("""#!/usr/bin/env bash
set -euo pipefail
THIS_DIR=$PWD
KERNELS=(example)
NVCC_BUILT=(example)
ARCH_VARIANTS=(example)
RELEASE_ARCH=120a
. ../build_common.sh
build_all "$@"
""", encoding="utf-8")
        (domain / "example.cu").write_text('#include "common.cuh"\n')
        (domain / "common.cuh").write_text('#include "inner.cuh"\n')
        self.header = domain / "inner.cuh"
        self.header.write_text("// shared input\n")
        for name, target in (("example", "80"), ("example.sm75", "75"), ("example.sm120", "120a")):
            (self.cuda / "Ptx" / (name + ".ptx")).write_text(
                f".version 9.0\n.target sm_{target}\n.visible .entry run(.param .align 8 .b8 x[16], .param .u32 y) {{ ret; }}\n")
        patches = patch.object(ptx, "CUDA", self.cuda)
        patches.start()
        self.addCleanup(patches.stop)
        # Simulate the compiler outputs without using the checkout as a release source.
        def compile_fixture(root):
            for item in (self.cuda / "Ptx").glob("*.ptx"):
                (root / "Ptx" / item.name).write_bytes(b"// release 13.0, V13.0.88\n" + ptx.lf(item))

        compiler = patch.object(ptx, "compile_all", side_effect=compile_fixture)
        self.compile = compiler.start()
        self.addCleanup(compiler.stop)
        ptx.stage(self.stage)
        self.compile.assert_called_once()

    def bundle(self, corrupt=False):
        with zipfile.ZipFile(self.package, "w") as archive:
            archive.write(self.stage / ptx.MANIFEST, ptx.MANIFEST)
            for f in (self.stage / "Ptx").glob("*.ptx"):
                data = f.read_bytes()
                if corrupt and f.name == "example.sm75.ptx":
                    data += b"\n"
                archive.writestr("ptx/" + f.name, data)
        return ptx.sha(self.package.read_bytes())

    def test_compiler_variants_and_offline_restore(self):
        modules = json.loads((self.stage / ptx.MANIFEST).read_bytes())["modules"]
        self.assertEqual("nvcc", modules["example.ptx"]["compiler"])
        self.assertEqual("nvrtc", modules["example.sm75.ptx"]["compiler"])
        self.assertEqual("sm_120a", modules["example.sm120.ptx"]["target"])
        self.assertEqual({"example.ptx", "example.sm75.ptx", "example.sm120.ptx"}, set(modules))
        self.assertIn("Kernels/test/inner.cuh", modules["example.ptx"]["includes"])
        self.assertEqual([".align 8 .b8[16]", ".u32"], modules["example.ptx"]["entries"]["run"])
        digest = self.bundle()
        ptx.verify(self.stage, self.package)
        (self.cuda / "Ptx/example.ptx").unlink()
        ptx.restore(self.package, digest, self.output)
        ptx.verify(self.stage, self.output / "Ptx")
        with self.assertRaises(FileExistsError):
            ptx.restore(self.package, digest, self.output)

    def test_only_cuda_project_copies_staged_ptx(self):
        # A tracked glob in an executable can silently win over the project reference.
        # Evaluate real SDK items against a stage whose names differ from the checkout.
        root = Path(__file__).resolve().parents[2]
        stage = self.stage.resolve()
        cuda = "src/HartsyInference.Cuda"
        for project in (cuda, "tools/OpParity", "tools/GenCapture", "benchmarks/HartsyInference.GpuBenchmarks"):
            with self.subTest(project=project):
                items = json.loads(subprocess.check_output([
                    "dotnet", "msbuild", root / project / (Path(project).name + ".csproj"), "-nologo",
                    "-p:TargetFramework=net10.0", f"-p:HartsyPtxStage={stage}", "-getItem:Content,None",
                ], env=dict(os.environ, DOTNET_NOLOGO="1")))["Items"]
                copies = [item for group in items.values() for item in group
                          if item["Extension"].lower() == ".ptx"
                          and any(item.get(k) not in (None, "", "Never")
                                  for k in ("CopyToOutputDirectory", "CopyToPublishDirectory"))]
                expected = list((stage / "Ptx").glob("*.ptx")) if project == cuda else []
                self.assertCountEqual([Path(item["FullPath"]) for item in copies], expected)
                for item in copies:
                    self.assertEqual("Always", item["CopyToOutputDirectory"])
                    self.assertEqual("Always", item["CopyToPublishDirectory"])

    def test_unlisted_source_refuses_staging(self):
        (self.cuda / "Kernels/test/orphan.cu").write_text("// missing build entry")
        with self.assertRaisesRegex(ValueError, "orphan.cu"):
            ptx.stage(self.output)
        self.compile.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_noncompiler_module_refuses_verification(self):
        path = self.stage / ptx.MANIFEST
        document = json.loads(path.read_bytes())
        document["modules"]["example.ptx"]["compiler"] = "handwritten"
        path.write_bytes(ptx.manifest_bytes(document))
        with self.assertRaisesRegex(ValueError, "compiled CUDA"):
            ptx.verify(self.stage, self.stage / "Ptx")

    def test_tracked_snapshot_is_not_a_release(self):
        path = self.stage / ptx.MANIFEST
        document = json.loads(path.read_bytes())
        document["mode"] = "tracked"
        path.write_bytes(ptx.manifest_bytes(document))
        with self.assertRaisesRegex(ValueError, "rebuilt"):
            ptx.verify(self.stage, self.stage / "Ptx")
        digest = self.bundle()
        with self.assertRaisesRegex(ValueError, "Stale CUDA"):
            ptx.restore(self.package, digest, self.output)

    def test_changed_include_fails_before_restore(self):
        digest = self.bundle()
        self.header.write_text("// updated\n")
        with self.assertRaisesRegex(ValueError, "Stale CUDA"):
            ptx.verify(self.stage, self.package)
        with self.assertRaisesRegex(ValueError, "Stale CUDA"):
            ptx.restore(self.package, digest, self.output)
        self.assertFalse(self.output.exists())

    def test_corrupt_bytes_and_package_pin(self):
        digest = self.bundle(corrupt=True)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            ptx.restore(self.package, "0" * 64, self.output)
        with self.assertRaisesRegex(ValueError, "example.sm75"):
            ptx.verify(self.stage, self.package)
        with self.assertRaisesRegex(ValueError, "corrupt package"):
            ptx.restore(self.package, digest, self.output)
        self.assertFalse(self.output.exists())

    def test_missing_extra_or_incompatible_files(self):
        files = self.cuda / "Ptx"
        extra = files / "surprise.ptx"
        extra.write_bytes(b"\n")
        with self.assertRaisesRegex(ValueError, "surprise.ptx"):
            ptx.stage(self.output)
        extra.unlink()
        tuned = files / "example.sm120.ptx"
        valid = tuned.read_text()
        for bad in (valid.replace("120a", "120"), valid.replace("9.0", "9.3")):
            tuned.write_text(bad)
            with self.assertRaisesRegex(ValueError, "example.sm120.ptx"):
                ptx.stage(self.output)
        tuned.unlink()
        with self.assertRaisesRegex(ValueError, "example.sm120.ptx"):
            ptx.stage(self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
