"""Coverage checks for the offline replay report."""

import csv
import unittest

import followup


class FollowupTests(unittest.TestCase):
    def test_published_modality_counts_match_deduplicated_csv_results(self):
        catalog, _ = followup.read_catalog()
        with (followup.HERE / "FOLLOWUP.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = [followup.Row(**row) for row in csv.DictReader(source)]
        table = followup.coverage_table(catalog, rows)
        self.assertTrue(table.endswith(f"| {len(catalog)} |"))
        report = (followup.HERE / "VERIFICATION.md").read_text(encoding="utf-8")
        self.assertEqual(followup.update_table(report, table), report,
                         "Run python -B tools/MemoryCampaign/followup.py --table-only after updating results.")

    def test_table_update_refuses_to_replace_neighboring_prose(self):
        table = followup.coverage_table({("Image", "model", ""): "completed"}, [])
        self.assertIn("| Total | 1 | 0 | 0 | 0 | 1 |", table)
        for report in ("", table + "\n" + table, table + "\nAdditional text\n\nNext"):
            with self.assertRaises(ValueError):
                followup.update_table(report, table)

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

    def test_process_limit_counts_as_an_unsuccessful_attempt_even_with_output(self):
        catalog = {("Mesh", "budget3d-idol", ""): "unexecuted"}
        result = dict(Modality="Mesh", Model="budget3d-idol", Backend="cpu", Status="process-limit",
                      ExitCode=0, Outputs=["file"], Milliseconds=213, MaximumProcessMiB=8192,
                      PeakWorkingSet=7 << 30, SampledPrivateBytes=8 << 30)
        stopped = followup.observation(catalog, "trial", "example", result)
        self.assertEqual((stopped.Status, stopped.ElapsedMs, stopped.PeakWorkingSetBytes),
                         ("process-limit", 213, 7 << 30))
        self.assertEqual(followup.modality_coverage(catalog, [stopped]), {"Mesh": [0, 1, 0, 0]})
        retry = followup.observation(catalog, "retry", "example", dict(result, Status="completed"))
        self.assertEqual(followup.modality_coverage(catalog, [stopped, retry]), {"Mesh": [1, 0, 0, 0]})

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
