"""Run python -B -m unittest discover -s tools/MemoryCampaign -p test_recipes.py."""

import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import recipes


class RecipeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.scan = {}

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def header(self, name, shapes):
        # Shape metadata stands in for a successful engine scan. These are never loaded.
        header = {key: {"shape": value, "dtype": "F32"} for key, value in shapes.items()}
        metadata = json.dumps(header).encode()
        path = self.write(name, len(metadata).to_bytes(8, "little") + metadata + b"\0")
        stat = path.stat()
        identity = f"{stat.st_dev}-{stat.st_ino}" if stat.st_ino else str(path)
        self.scan[identity] = dict(Identity=identity, Status="header", Tensors=len(shapes),
                                   Bytes=stat.st_size, ModifiedTicks=stat.st_mtime_ns // 100 + 621355968000000000)
        return path

    def test_alternate_da3_and_stale_stamp(self):
        shapes = recipes.PROFILES["da3-s"].shapes
        weights = self.header("relocated.safetensors", {**shapes, "model.backbone.embeddings.camera_token": [1, 2, 384]})
        image = self.write("input.png", b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + (128).to_bytes(4, "big") * 2)
        job = recipes.visual(self.scan, "da3-s", self.root, weights, image)
        self.assertEqual(job["Arguments"], ["vision", str(image), "--model-path", str(weights)])
        self.assertEqual(job["Backend"], "cpu")
        self.assertGreater(job["HostGuard"]["LaunchRamMiB"], job["HostGuard"]["MinimumRamMiB"])
        weights.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "stale"):
            recipes.visual(self.scan, "da3-s", self.root, weights, image)

    def test_missing_encoder_and_newest_scan_failure(self):
        profile = recipes.PROFILES["flux2-klein-4b"]
        self.header(profile.path, profile.shapes)
        with self.assertRaises(FileNotFoundError):
            recipes.visual(self.scan, "flux2-klein-4b", self.root)
        row = next(iter(self.scan.values()))
        log = self.write("headers.jsonl", ("\n".join(map(json.dumps, [row, {**row, "Status": "error"}]))).encode())
        with self.assertRaisesRegex(ValueError, "stale"):
            recipes.visual(recipes.observations(log), "flux2-klein-4b", self.root)

    def test_pocket_default_and_selected_speakers(self):
        repo = Path("audio/tts/kyutai--pocket-tts-without-voice-cloning")
        lang = repo / "languages/english"
        self.write(repo / "tokenizer.model", b"tokenizer")
        self.header(lang / "model.safetensors", {"flow_lm.bos_before_voice": [1, 1, 1024],
                                                 "flow_lm.conditioner.embed.weight": [4001, 1024]})
        state = {f"transformer.layers.{i}.self_attn/cache": [2, 1, 80, 16, 64] for i in range(6)}
        default = self.header(lang / "embeddings/alba.safetensors", state)
        second = self.header(lang / "embeddings/anna.safetensors", state)
        jobs = list(recipes.speech(self.scan, "pockettts", self.root))
        self.assertEqual([job["Arguments"][3] for job in jobs], ["alba", "anna"])
        self.assertEqual(jobs[1]["Files"][-2:], [str(default), str(second)])
        with self.assertRaises(ValueError):
            list(recipes.speech(self.scan, "pockettts", self.root, "../speaker"))
        state["transformer.layers.4.self_attn/cache"][2] = 81
        self.header(lang / "embeddings/alba.safetensors", state)
        with self.assertRaisesRegex(ValueError, "speaker state"):
            list(recipes.speech(self.scan, "pockettts", self.root, "anna"))

    def test_magenta_cpu_uses_one_frame_after_lookahead_without_text(self):
        files = [self.header(name, {"test": [1]}) for name in recipes.MAGENTA_FILES]
        stamps = {name: (1, path.stat().st_size) for name, path in zip(recipes.MAGENTA_FILES, files)}
        with self.assertRaisesRegex(ValueError, "Unexpected catalog release"):
            recipes.magenta(self.scan, self.root)
        log = self.write("headers.jsonl", b"\n".join(json.dumps(row).encode() for row in self.scan.values()))
        manifest = self.root / "magenta.json"
        argv = ["recipes.py", str(log), "magenta-rt3", str(self.root), str(manifest)]
        with patch.dict(recipes.MAGENTA_FILES, stamps), patch("sys.stdout", StringIO()):
            with patch("sys.argv", argv + ["--weights", str(files[0])]), patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
                recipes.main()
            self.assertFalse(manifest.exists())
            with patch("sys.argv", argv):
                recipes.main()
            files[1].write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "stale header"):
                recipes.magenta(self.scan, self.root)
        job, = json.loads(manifest.read_bytes())
        self.assertEqual((job["Modality"], job["Model"], job["Backend"], job["Extension"], job["TimeoutSeconds"]),
                         ("LiveMusic", "magenta-rt3", "cpu", ".wav", 1200))
        self.assertEqual(job["Files"], list(map(str, files)))
        self.assertEqual(job["Arguments"], ["live-music", "--model-path", str(self.root), "--seconds", "0.08",
                                             "--temperature", "0", "--seed", "0"])
        self.assertEqual(job["HostGuard"], dict(LaunchRamMiB=28672, LaunchCommitMiB=32768, MinimumRamMiB=8192,
                                                 MinimumCommitMiB=10240, MaximumProcessMiB=22528, WaitSeconds=0))

    def haru_fixture(self):
        repo = Path("tts/higurashi-ai--Haru-4B")
        weights = self.header(repo / "model.safetensors", {"test": [1]})
        sidecars = [self.write(repo / name, name.encode()) for name in ("config.json", "tokenizer.json")]
        pins = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sidecars}
        self.enterContext(patch.object(recipes, "HARU_RELEASE", (1, weights.stat().st_size)))
        self.enterContext(patch.dict(recipes.HARU_SIDECARS, pins))
        recording = self.root / "recording.wav"
        with wave.open(str(recording), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", ""))
            audio.writeframes(b"\0\0\1\0" * 1601)
        return recording, weights, *sidecars

    def test_haru_manifest_is_only_native_bounded_duplex(self):
        files = self.haru_fixture()
        log = self.write("headers.jsonl", json.dumps(next(iter(self.scan.values()))).encode())
        manifest = self.root / "haru.json"
        argv = ["recipes.py", str(log), "haru", str(self.root), str(manifest), "--recording", str(files[0])]
        with patch("sys.argv", argv), patch("sys.stdout", StringIO()):
            argv.extend(["--weights", str(files[1])])
            with patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
                recipes.main()
            self.assertFalse(manifest.exists())
            del argv[-2:]
            recipes.main()
        job, = json.loads(manifest.read_bytes())
        self.assertEqual(job["Root"], str(self.root))
        self.assertEqual(job["Files"], list(map(str, files)))
        self.assertEqual(job["Arguments"], ["duplex", str(files[0]), "--speak-first", "--temperature", "0",
                                            "--max-frames", "24", "--seed", "42"])
        self.assertEqual((job["Model"], job["Backend"], job["Modality"], job["Extension"], job["TimeoutSeconds"]),
                         ("haru", "cpu", "Speech", ".wav", 1800))
        self.assertEqual(job["HostGuard"], dict(LaunchRamMiB=24576, LaunchCommitMiB=30720, MinimumRamMiB=8192,
                                                MinimumCommitMiB=10240, MaximumProcessMiB=16384, WaitSeconds=0))

    def test_haru_rejects_stale_scan_standins_and_wrong_companions(self):
        recording, _, config, tokenizer = self.haru_fixture()
        with self.assertRaisesRegex(ValueError, "stale"):
            recipes.haru({}, self.root, recording)
        manifest = self.write(".hartsy-standins.json", b"{}")
        with self.assertRaisesRegex(ValueError, "stand-ins"):
            recipes.haru(self.scan, self.root, recording)
        manifest.unlink()
        tokenizer.unlink()
        with self.assertRaises(FileNotFoundError):
            recipes.haru(self.scan, self.root, recording)
        config.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "pinned Haru config"):
            recipes.haru(self.scan, self.root, recording)

    def test_haru_rejects_malformed_constant_and_oversize_recordings(self):
        recording, *_ = self.haru_fixture()
        data = recording.read_bytes()
        for payload in (data[:-2], data[:44] + bytes(len(data) - 44), data + bytes(24 * 3200 * 2)):
            recording.write_bytes(payload)
            with self.assertRaises(ValueError):
                recipes.haru(self.scan, self.root, recording)

    def test_pixvid_requires_matching_index(self):
        profile = recipes.PROFILES[recipes.PIXVID]
        primary = self.header(profile.path, profile.shapes)
        self.header(*recipes.UMT5)
        config = dict(patch_size=16, pool=1, shift=15, sigma_min=0.05, width=832, height=480, num_frames=21)
        release = dict(model_type="pixvid-t2v", model_name="t2v-1p3b-480p", config=config)
        self.write(primary.with_name("config.json"), json.dumps(release).encode())
        index = primary.with_name("model.safetensors.index.json")
        self.write(index, b'{"weight_map":{"w_x.weight":"wrong"}}')
        with self.assertRaisesRegex(ValueError, "shard mismatch"):
            recipes.visual(self.scan, recipes.PIXVID, self.root)
        self.write(index, json.dumps({"weight_map": {"w_x.weight": primary.name}}).encode())
        self.assertEqual(recipes.visual(self.scan, recipes.PIXVID, self.root)["Modality"], "Video")
        release["model_type"] = "pixvid-world-model"
        self.write(primary.with_name("config.json"), json.dumps(release).encode())
        with self.assertRaisesRegex(ValueError, "Wrong PixVid"):
            recipes.visual(self.scan, recipes.PIXVID, self.root)

    def shape_fixture(self, family):
        folder = Path("3D") / family
        shapes = recipes.SHAPE_PROJECTIONS if family in recipes.SHAPE else {"decoder.weight": [1]}
        weights = self.header(folder / "model.fp16.safetensors", shapes)
        config = self.write(folder / "config.yaml", family.encode())
        release = (len(shapes), weights.stat().st_size, hashlib.sha256(config.read_bytes()).hexdigest())
        return [weights, config], release

    def test_idol_variants_pin_only_used_assets_and_valid_flags(self):
        image = self.write("cutout.png", b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + (256).to_bytes(4, "big") * 2)
        folder = self.root / "3D/idol"
        for family, primary, options in [
                ("idol", "idol_fp16", ["--guidance", "0"]),
                ("idol-turbo", "idol_fp16", []),
                ("budget3d-idol", "budget3d_idol", ["--guidance", "0", "--budget", "0.0625"]),
                ("budget3d-idol-turbo", "budget3d_idol_turbo", ["--budget", "0.0625"])]:
            with self.subTest(family=family), patch.object(recipes, "idol_cutout") as cutout:
                files = [folder / f"diffusion_models/{primary}.safetensors", folder / "clip_vision/dino_v3_vit_h_bf16.safetensors",
                         folder / "vae/flux2-vae.safetensors", folder / "vae/idol_decoder_fp16.safetensors"]
                if family == "idol-turbo":
                    files.extend(folder / f"loras/idol_turbo_{phase}_comfy.safetensors" for phase in ("slow", "fast"))
                for path in files:
                    self.write(path, b"fixture")
                with patch.object(recipes, "release_weight", side_effect=lambda _, path, count, size: path) as check:
                    job = recipes.catalog_case(self.scan, family, self.root, image)
                cutout.assert_called_once_with(image)
                self.assertEqual([call.args[1] for call in check.call_args_list], files)
                self.assertEqual(job["Files"], list(map(str, [image, *files])))
                self.assertEqual(job["Arguments"], ["3d", str(image), "--model-path", str(files[0]), "--steps", "1",
                                                    *options, "--splats", "32768", "--seed", "42"])
                self.assertEqual([job[k] for k in ("Root", "Backend", "Model", "Modality", "Extension")],
                                 [str(self.root), "cpu", family, "Mesh", ".ply"])
                self.assertEqual(job["HostGuard"], dict(LaunchRamMiB=15360, LaunchCommitMiB=19456, MinimumRamMiB=8192,
                                                        MinimumCommitMiB=10240, WaitSeconds=0, MaximumProcessMiB=8192))

    def test_idol_requires_real_alpha_to_avoid_an_unlisted_matting_pass(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is optional outside the Idol recipe")
        image = self.root / "input.png"
        for mode, color in [("RGB", (255, 0, 0)), ("RGBA", (255, 0, 0, 255)), ("RGBA", (255, 0, 0, 0))]:
            Image.new(mode, (16, 16), color).save(image)
            with self.assertRaisesRegex(ValueError, "RGBA|transparent"):
                recipes.catalog_case(self.scan, "idol", self.root, image)
        cutout = Image.new("RGBA", (16, 16))
        cutout.paste((255, 0, 0, 255), (4, 4, 12, 12))
        cutout.save(image)
        self.header("3D/idol/diffusion_models/idol_fp16.safetensors", {"wrong": [1]})
        with self.assertRaisesRegex(ValueError, "Unexpected catalog release"):
            recipes.catalog_case(self.scan, "idol", self.root, image)

    def test_catalog_shapes_retain_mini_command_and_all_inputs(self):
        image = self.write("shapes 256.png", b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + (256).to_bytes(4, "big") * 2)
        vae, flash = self.shape_fixture("hunyuan3d-vae-turbo")
        for family in ("hunyuan3d", "hunyuan3d-fast", "hunyuan3d-mini", "hunyuan3d-mv", "hunyuan3d-turbo"):
            files, release = self.shape_fixture(family)
            with self.subTest(family=family), patch.dict(recipes.SHAPE, {family: release}), patch.object(recipes, "FLASH_VAE", flash):
                job = recipes.catalog_case(self.scan, family, self.root, image)
                self.assertEqual(job["Arguments"], ["3d", str(image), "--model-path", str(files[0]),
                                                    "--steps", "1", "--grid", "16", "--seed", "42"])
                self.assertEqual([job[k] for k in ("Root", "Backend", "Model", "Modality", "Extension")],
                                 [str(self.root), "cpu", family, "Mesh", ".glb"])
                if family == "hunyuan3d-turbo":
                    files.extend(vae)
                self.assertEqual(job["Files"], list(map(str, [image, *files])))
                launch = 20480 if family == "hunyuan3d-mini" else 24576
                self.assertEqual(job["HostGuard"], dict(LaunchRamMiB=launch, LaunchCommitMiB=launch + 4096,
                                                        MinimumRamMiB=8192, MinimumCommitMiB=10240,
                                                        WaitSeconds=0, MaximumProcessMiB=launch - 8192))

    def test_turbo_requires_matching_configs_and_scanned_flash_decoder(self):
        family = "hunyuan3d-turbo"
        image = self.write("input.png", b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + (256).to_bytes(4, "big") * 2)
        files, release = self.shape_fixture(family)
        vae, flash = self.shape_fixture("hunyuan3d-vae-turbo")
        with patch.dict(recipes.SHAPE, {family: release}), patch.object(recipes, "FLASH_VAE", flash):
            with self.assertRaisesRegex(ValueError, "--image"):
                recipes.catalog_case(self.scan, family, self.root)
            vae[1].write_bytes(files[1].read_bytes())
            with self.assertRaisesRegex(ValueError, "configuration"):
                recipes.catalog_case(self.scan, family, self.root, image)
            vae[0].write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "stale"):
                recipes.catalog_case(self.scan, family, self.root, image)

    def test_catalog_cli_resolves_root_and_refuses_path_override(self):
        family = "hunyuan3d-fast"
        files, release = self.shape_fixture(family)
        image = self.write("input.png", b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + (256).to_bytes(4, "big") * 2)
        log = self.write("headers.jsonl", "\n".join(map(json.dumps, self.scan.values())).encode())
        manifest = self.root / "manifest.json"
        argv = ["recipes.py", str(log), family, str(self.root / "3D" / ".."), str(manifest), "--image", str(image)]
        with patch.dict(recipes.SHAPE, {family: release}), patch("sys.argv", argv), patch("sys.stdout", StringIO()):
            argv.extend(["--weights", str(files[0])])
            with patch("sys.stderr", StringIO()) as error, self.assertRaises(SystemExit):
                recipes.main()
            self.assertIn("Catalog-only", error.getvalue())
            self.assertFalse(manifest.exists())
            del argv[-2:]
            recipes.main()
            job, = json.loads(manifest.read_bytes())
            self.assertEqual(job["Root"], str(self.root))
            self.assertEqual(job["Model"], family)
            self.assertEqual(job["Files"], list(map(str, [image, *files])))

    def test_fastframes_requires_inspected_archive_and_all_companions(self):
        files = [self.header(path, recipes.UMT5[1] if path == recipes.UMT5[0] else {"test": [1]})
                 for path in recipes.FASTFRAMES]
        releases = {name: (1, path.stat().st_size) for name, path in zip(recipes.FASTFRAMES, files)}
        with patch.dict(recipes.FASTFRAMES, releases):
            job = recipes.catalog_case(self.scan, "fastframes-s", self.root)
            self.assertEqual(job["Files"], list(map(str, files)))
            self.assertEqual(job["Arguments"][2:], ["--model-path", str(files[0]), "--width", "832", "--height", "480", "--frames", "5",
                                                    "--steps", "4", "--cfg", "1", "--seed", "42"])
            self.assertEqual(job["Extension"], ".png")
            self.assertEqual(job["HostGuard"]["MaximumProcessMiB"], 22528)
            self.assertEqual(job["Modality"], "Video")
            row = next(iter(self.scan.values()))
            row["Status"] = "uninspected-format"
            with self.assertRaisesRegex(ValueError, "stale"):
                recipes.catalog_case(self.scan, "fastframes-s", self.root)
            row.update(Status="header", Tensors=2)
            with self.assertRaisesRegex(ValueError, "catalog release"):
                recipes.catalog_case(self.scan, "fastframes-s", self.root)
            row["Tensors"] = 1
            files[-1].unlink()
            with self.assertRaises(FileNotFoundError):
                recipes.catalog_case(self.scan, "fastframes-s", self.root)
