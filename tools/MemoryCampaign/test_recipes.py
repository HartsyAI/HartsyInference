"""Run python -B -m unittest discover -s tools/MemoryCampaign -p test_recipes.py."""

import json
from pathlib import Path
import tempfile
import unittest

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
