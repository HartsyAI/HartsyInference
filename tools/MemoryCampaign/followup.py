"""Summarize finished CPU replays in FOLLOWUP.csv without changing COVERAGE.csv.

Run python tools/MemoryCampaign/followup.py after any batch. Positional paths
replace the default CPU result directories. Each batch retains one current
result per case, including preflight refusals. Completion counts deduplicate
(modality, model, catalog variant) and certify nonempty output only. Use
--dry-run for a subset. Publishing refuses to discard previous cases.
"""

import argparse
from collections import Counter, namedtuple
import csv
import json
from pathlib import Path
import re
import tempfile


HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "artifacts/memory/raid-runs"
BATCHES = {
    RUNS / f"{name}-day2": name
    for name in ("guarded", "additional", "retry", "streaming", "enhance", "deformer", "sdxl", "idle", "dinov3")
}
for name in (
    "vision-day7k", "offline-cpu7", "sd15-cpu8", "asr8", "kyutai8", "asr8r", "supplement8", "asr9d", "asr9j",
    "ab9u-branch1", "ab9u-branch2", "sp10a", "da10h", "sp10r", "sp10w",
    "rvc10z", "rvc10z2", "rvc11d", "rvc11d2", "rvc11g",
    "sp12b", "da12d", "cosy12j", "hr12n", "llama12q", "mesh12z", "mesh12za", "mesh13b", "part13p", "csm14e", "part16p",
    "da17ab-branch1", "da17ab-branch2", "idol16", "idol17q", "idol18tile", "sound180", "sound181", "sound183", "da18check",
    "day27t-piper", "day27y-dinov3copy", "day27y-rmbgcopy",
    "d28-sound190", "d28-sound191", "d28-sam19", "day30-index25",
):
    BATCHES[RUNS / name] = name
DEFAULTS = tuple(directory for directory in BATCHES if directory.is_dir())
Row = namedtuple("Row", "Batch Case Modality Model CatalogVariant SelectorVariant "
                        "OriginalWorktreeCLI Status ElapsedMs PeakWorkingSetBytes "
                        "LaunchRamBytes LaunchCommitBytes")
STATUSES = {
    "completed", "failed", "missing-output", "missing-assets", "worker-error", "timeout", "process-limit",
    "host-unknown", "host-unavailable", "host-pressure",
    "commit-unknown", "commit-unavailable", "commit-pressure",
}
# Only publish reviewed selector hints. A variant may contain a path, repo or token.
HINTS = set("""
    libritts deformer_s htdemucs htdemucs_6s tiny tiny.en base base.en small small.en
    medium medium.en distil-large-v3 distil-large-v3.5 large-v2 large-v3 large-v3.5 large-v3-turbo 1b-en-fr 2.6b-en
    air v1-base 1.4 1.5 v1_5 0.6B-CustomVoice 0.6B-Base 1.7B-CustomVoice 1.7B-Base
    1.7B-VoiceDesign 0.5B 2-0.5b transformer 1.6b-en-fr 1b 1.5b 1.6b
""".split())

# The additional-day2 manifest and CLI log identify a local Nano folder under
# the full-family selector. A folder name or the public short ID alone is insufficient.
NANO_CASE = "7D4EF1D6CB0F53CF323834E0BC9DBF376C5775B4ADDA7952EB145E56229A1088"
NANO_KEY = ("Transcribe", "coheretranscribenano", "")


def catalog_key(catalog, modality, selector):
    """Resolve exact IDs first, then named variants, then unversioned families."""
    model, _, hint = selector.partition(":")
    if (modality, selector, "") in catalog:
        return (modality, selector, ""), ""
    if (modality, model, hint) in catalog:
        return (modality, model, hint), hint
    key = modality, model, ""
    if key not in catalog or any(m == modality and name == model and v for m, name, v in catalog):
        raise ValueError("Unmatched catalog variant. Check the local selector before counting it.")
    if model == "coheretranscribe":
        leaf = hint.replace("\\", "/").rstrip("/").split("/")[-1]
        if leaf in ("cohere-transcribe-2", "cohere-transcribe-2-nano"):
            return key, leaf
    return key, hint if hint in HINTS else "withheld"


def number(value):
    if value is None:
        return "unknown"
    if type(value) is not int or value < 0:
        raise ValueError("Invalid replay metric.")
    return value


def observation(catalog, batch, case, result):
    """Export only catalog labels, reviewed status values and counters."""
    status = result["Status"]
    if result["Backend"] != "cpu" or status not in STATUSES:
        raise ValueError("Expected a CPU replay with a known status.")
    if status == "completed" and (result.get("ExitCode") != 0 or not result.get("Outputs")):
        raise ValueError("Completion lacks a successful exit or recorded output.")
    key, hint = catalog_key(catalog, result["Modality"], result["Model"])
    launch = result.get("LaunchCheck") or {}
    commit = ("n/a" if launch.get("CommitApplicable") is False
              else number(launch.get("AvailableCommitBytes")))
    # A blocked launch has no worker peak, even though the runner serializes zero.
    ran = result.get("ExitCode") is not None
    return Row(batch, case, *key, hint, catalog[key], status,
               number(result.get("Milliseconds")) if ran else "",
               number(result.get("PeakWorkingSet")) if ran else "",
               number(launch.get("AvailableRamBytes")), commit)


def summarize(catalog, directories):
    rows = []
    equivalents = {}
    pending = 0
    for index, directory in enumerate(dict.fromkeys(d.resolve() for d in directories), 1):
        batch = BATCHES.get(directory, f"batch-{index}")
        for folder in sorted(directory.iterdir()):
            if not folder.is_dir() or not re.fullmatch("[A-F0-9]{64}", folder.name):
                continue
            report = folder / "result.json"
            if not report.is_file():
                pending += 1
                continue
            # The opaque case fingerprint distinguishes explicit checkpoints with
            # identical model IDs. Never open generated files or copy log messages.
            result = json.loads(report.read_text(encoding="utf-8-sig"))
            row = observation(catalog, batch, "case-" + folder.name[:16], result)
            rows.append(row)
            if (folder.name == NANO_CASE and row.Status == "completed" and NANO_KEY in catalog
                    and (row.Modality, row.Model, row.CatalogVariant, row.SelectorVariant)
                    == ("Transcribe", "coheretranscribe", "", "cohere-transcribe-2-nano")):
                equivalents[row] = NANO_KEY
    rows.sort(key=lambda r: (r.Modality, r.Model, r.CatalogVariant, r.SelectorVariant, r.Batch, r.Case))
    return rows, pending, equivalents


def checkpoint_coverage(catalog, rows, equivalents):
    """Substitute a reviewed checkpoint identity for its selector, never credit both from one run."""
    covered = {key for key, status in catalog.items() if status == "completed"}
    for row in rows:
        if row.Status == "completed":
            covered.add(equivalents.get(row, (row.Modality, row.Model, row.CatalogVariant)))
    return covered


def publish(path, rows):
    """Keep the old report intact on incomplete scans or interrupted writes."""
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as source:
            previous = {(r["Batch"], r["Case"]) for r in csv.DictReader(source)}
        missing = previous - {(r.Batch, r.Case) for r in rows}
        if missing:
            raise ValueError(f"Missing {len(missing)} previously reported cases. Include all batches or use --dry-run.")
    target = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False)
    temporary = Path(target.name)
    try:
        with target:
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow(Row._fields)
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def modality_coverage(catalog, rows):
    """One outcome per original catalog key. Completed overrides earlier pressure or timeouts."""
    states = {key: {status} for key, status in catalog.items()}
    for row in rows:
        states[row.Modality, row.Model, row.CatalogVariant].add(row.Status)
    totals = {}
    for (modality, _, _), statuses in states.items():
        counts = totals.setdefault(modality, [0, 0, 0, 0])
        if "completed" in statuses:
            outcome = 0
        elif statuses.intersection({"failed", "host-pressure", "commit-pressure", "process-limit", "timeout",
                                   "missing-output", "worker-error"}):
            outcome = 1
        elif statuses - {"unexecuted"}:
            outcome = 2
        else:
            outcome = 3
        counts[outcome] += 1
    return dict(sorted(totals.items()))


def untried_by_resolution(catalog, resolutions, rows):
    """Split the untouched keys by the original resolver state, after merging explicit replays."""
    attempted = {(r.Modality, r.Model, r.CatalogVariant) for r in rows}
    return Counter(resolutions[key] for key, status in catalog.items()
                   if status == "unexecuted" and key not in attempted)


def read_catalog():
    with (HERE / "COVERAGE.csv").open(encoding="utf-8-sig", newline="") as source:
        catalog = {}
        resolutions = {}
        for row in csv.DictReader(source):
            key = row["Modality"], row["Model"], row["Variant"]
            if key in catalog:
                raise ValueError("Duplicate original catalog key.")
            catalog[key] = row["WorktreeCLI"]
            resolutions[key] = row["Resolution"]
    return catalog, resolutions


def coverage_table(catalog, rows):
    """One row per modality, including all retries and the frozen baseline."""
    counts = modality_coverage(catalog, rows)
    totals = [sum(column) for column in zip(*counts.values())]
    lines = [
        "| Modality | Output | Unsuccessful | Preflight only | Untried | Total |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in [*counts.items(), ("Total", totals)]:
        lines.append("| " + " | ".join(map(str, [name, *values, sum(values)])) + " |")
    return "\n".join(lines)


def update_table(document, table):
    header = table.splitlines()[0]
    if document.count(header) != 1:
        raise ValueError("Expected one follow-up modality table.")
    before, _, rest = document.partition(header)
    old, separator, after = rest.partition("\n\n")
    lines = old.splitlines()
    if (not separator or len(lines) < 3 or not lines[-1].startswith("| Total |")
            or any(not line.startswith("|") or line.count("|") != 7 for line in lines[1:])):
        raise ValueError("Expected the complete follow-up table, ending in Total.")
    return before + table + separator + after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--table-only", action="store_true",
                      help="Update the verification table from the published CSVs without local reports.")
    mode.add_argument("--dry-run", action="store_true", help="Print results without replacing FOLLOWUP.csv.")
    args = parser.parse_args()
    catalog, resolutions = read_catalog()
    if args.table_only:
        if args.directories:
            parser.error("--table-only reads the published reports, not case directories.")
        with (HERE / "FOLLOWUP.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = [Row(**row) for row in csv.DictReader(source)]
        doc = HERE / "VERIFICATION.md"
        doc.write_text(update_table(doc.read_text(encoding="utf-8"), coverage_table(catalog, rows)), encoding="utf-8")
        return
    rows, pending, equivalents = summarize(catalog, args.directories or DEFAULTS)
    if not rows:
        parser.error("No finished cases found. Previous report left intact.")
    if not args.dry_run:
        try:
            publish(HERE / "FOLLOWUP.csv", rows)
        except ValueError as error:
            parser.error(str(error))
    prior = {key for key, status in catalog.items() if status == "completed"}
    passed = [(r.Modality, r.Model, r.CatalogVariant) for r in rows if r.Status == "completed"]
    print(f"Completed {len(passed)}/{len(rows)} reported attempts. {pending} case directories lack results.")
    print(f"{len(set(passed))} distinct completed keys, {len(set(passed) - prior)} newly completed.")
    print(f"Original {len(prior)}/{len(catalog)}. Combined {len(prior.union(passed))}/{len(catalog)}.")
    for row, key in equivalents.items():
        print(f"Reviewed checkpoint substitution: {row.Batch}/{row.Case} {row.Model} -> {key[1]}.")
    print(f"Checkpoint-equivalent coverage: {len(checkpoint_coverage(catalog, rows, equivalents))}/{len(catalog)}. "
          "The table below counts CLI selectors.")
    for resolution, total in sorted(untried_by_resolution(catalog, resolutions, rows).items()):
        print(f"Untried ({resolution}) = {total}")
    print(coverage_table(catalog, rows))


if __name__ == "__main__":
    main()
