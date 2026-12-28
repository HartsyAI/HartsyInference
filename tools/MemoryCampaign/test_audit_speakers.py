"""Run python -B -m unittest discover -s tools/MemoryCampaign -p test_audit_speakers.py."""

import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave

import audit_speakers as speakers


class SpeakerAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cli = self.root / "app"
        self.cli.write_bytes(b"binary")
        self.weights = self.root / "model"
        self.weights.write_bytes(b"checkpoint")

    def work(self, voice):
        return dict(Model="pockettts", Root=str(self.root), Modality="Speech", Files=[str(self.weights)],
                    Arguments=["speak", "Ready.", "--voice", voice, "--seed", "42"], Extension=".wav")

    def folder(self, work):
        return self.root / speakers.fingerprint(speakers.binaries(self.cli), work)

    def record(self, work, values, rate=24000):
        folder = self.folder(work)
        trial = folder / "one"
        trial.mkdir(parents=True)
        path = trial / "samples.wav"
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            file.writeframes(struct.pack(f"<{len(values)}h", *values))
        result = dict(Model="pockettts", Modality="Speech", Backend="cpu", Status="completed",
                      ExitCode=0, Trial=str(trial), Outputs=[str(path)])
        (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return path

    def test_repeat_manifest_and_identical_samples(self):
        first, second, other = map(self.work, ["anna", "alba", "vera"])
        self.record(first, [12, -3])
        self.record(second, [12, -3])
        self.record(other, [13, -7])
        rows, extra = speakers.audit(self.cli, self.root, [first, first, second, other])
        self.assertEqual(extra, 0)
        self.assertEqual([r["Check"] for r in rows], ["duplicate-pcm", "duplicate-pcm", "ok"])
        self.assertEqual(rows[-1]["Peak"], 13)
        self.assertEqual(rows[-1]["Frames"], 2)

    def test_missing_output_unstarted_pending_and_changed_source(self):
        first, second, third = map(self.work, ["a", "b", "c"])
        self.record(first, [0, 3]).unlink()
        self.folder(third).mkdir()
        rows, _ = speakers.audit(self.cli, self.root, [first, second, third])
        self.assertEqual([r["Check"] for r in rows], ["absent-output", "not-run", "no-result"])
        self.weights.unlink()
        rows, extra = speakers.audit(self.cli, self.root, [first])
        self.assertEqual((rows[0]["Check"], extra), ("absent-input", 2))

    def test_wav_failures(self):
        works = [self.work(v) for v in ("a", "b", "c", "d")]
        self.record(works[0], [])
        self.record(works[1], [0, 0])
        self.record(works[2], [0, 1], rate=16000)
        truncated = self.record(works[3], [0, 1])
        truncated.write_bytes(truncated.read_bytes()[:-2])
        rows, _ = speakers.audit(self.cli, self.root, works)
        self.assertEqual([r["Check"] for r in rows], ["empty", "silent", "invalid-wav", "invalid-wav"])

    def test_order_defaults_and_guard_affect_case_identity(self):
        original = self.work("anna")
        with_defaults = dict(reversed(original.items()), TimeoutSeconds=600, Backend="cpu", HostGuard=None)
        self.assertEqual(self.folder(original), self.folder(with_defaults))
        self.assertNotEqual(self.folder(original), self.folder(dict(original, HostGuard={"LaunchRamMiB": 4608})))
        self.assertNotEqual(self.folder(original), self.folder(self.work("alba")))

    def test_optional_process_limit_preserves_old_guard_fingerprint(self):
        # No file stamps, so the pre-change fingerprint is stable across machines.
        work = dict(Model="pockettts", Modality="Speech", Root="models", Files=[],
                    Arguments=["speak", "Ready."], Extension=".wav")
        def key(**guard):
            return speakers.fingerprint("fixture", dict(work, HostGuard=dict(LaunchRamMiB=4608, **guard)))

        self.assertEqual(key(), "6FF985D521E23289A449413A3D7215AC6E2DEE8903F68AF50DD7BE17AE944453")
        self.assertEqual(key(), key(MaximumProcessMiB=None))
        self.assertNotEqual(key(), key(MaximumProcessMiB=8192))
        self.assertNotEqual(key(MaximumProcessMiB=4096), key(MaximumProcessMiB=8192))

    def test_preflight_and_untrusted_report(self):
        work = self.work("anna")
        path = self.record(work, [0, 1])
        report = self.folder(work) / "result.json"
        data = json.loads(report.read_text())
        report.write_text(json.dumps(dict(data, Status="host-unavailable", ExitCode=None, Outputs=[])))
        rows, _ = speakers.audit(self.cli, self.root, [work])
        self.assertEqual(rows[0]["Check"], "host-unavailable")
        report.write_text(json.dumps(dict(data, Outputs=[str(path.parent.parent / "outside.wav")])))
        rows, _ = speakers.audit(self.cli, self.root, [work])
        self.assertEqual(rows[0]["Check"], "invalid-output")
        report.write_text("{")
        rows, _ = speakers.audit(self.cli, self.root, [work])
        self.assertEqual(rows[0]["Check"], "unreadable-result")
