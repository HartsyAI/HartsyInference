"""Coverage checks for the offline replay report."""

import unittest

import followup


class FollowupTests(unittest.TestCase):
    def test_retries_and_checkpoint_aliases_count_once_per_modality_and_catalog_variant(self):
        catalog = {
            ("Text", "demo", ""): "completed",
            ("Image", "demo", ""): "timeout",
            ("Speech", "voice", "small"): "unexecuted",
            ("Speech", "voice", "large"): "unexecuted",
            ("Vision", "seg", ""): "unexecuted",
        }

        def observe(modality, model, status):
            return followup.observation(catalog, "retry", "example", dict(
                Modality=modality, Model=model, Backend="cpu", Status=status,
                ExitCode=0 if status == "completed" else None, Outputs=["file"]))

        rows = [
            observe("Text", "demo", "host-unavailable"),
            observe("Image", "demo", "host-unavailable"),
            observe("Speech", "voice:small", "host-pressure"),
            observe("Speech", "voice:small", "completed"),
            observe("Speech", "voice:small", "completed"),
            observe("Speech", "voice:large", "commit-unavailable"),
        ]
        self.assertEqual(followup.modality_coverage(catalog, rows), {
            "Text": [1, 0, 0, 0],
            "Image": [0, 1, 0, 0],
            "Speech": [1, 0, 1, 0],
            "Vision": [0, 0, 0, 1],
        })

        resolutions = {key: "unresolved" for key in catalog}
        resolutions["Vision", "seg", ""] = "catalog path"
        self.assertEqual(followup.untried_by_resolution(catalog, resolutions, rows), {"catalog path": 1})

    def test_unverified_output_is_never_a_completed_run(self):
        for code, outputs in ((None, ["file"]), (1, ["file"]), (0, [])):
            with self.assertRaises(ValueError):
                followup.observation({}, "retry", "example", dict(
                    Backend="cpu", Status="completed", ExitCode=code, Outputs=outputs))

    def test_only_reviewed_variant_labels_are_exported(self):
        key, hint = followup.catalog_key({("Speech", "voice", ""): "unexecuted"},
                                         "Speech", "voice:/local/private/checkpoint")
        self.assertEqual(key, ("Speech", "voice", ""))
        self.assertEqual(hint, "withheld")
