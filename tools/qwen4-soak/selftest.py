#!/usr/bin/env python3
"""Self-test of the soak harness, without a model. Stdlib only; a few minutes on a laptop.

    python3 tools/qwen4-soak/selftest.py [--out DIR] [--skip-faults]

1. Tasks: every coding task's seed FAILS its hidden grading and its reference solution (and the alternative one, where
   there is one) PASSES it; the mutation task's reference suite kills enough mutants; the long-file seed has 600+ lines.
2. Detectors: the output-integrity heuristics and the probe grading on known inputs.
3. Clean run against mock_server.py: interrupted part-way by a STOP file, then finished with --resume. Every verdict
   must PASS, the run must cross 2+ compactions, ask recall probes and the needle, and the event log must hold each
   record once.
4. Fault injection: one run per verdict with a fault aimed at it; that verdict must FAIL.

Exit code 0 when every check holds. Results: <out>/selftest.json and <out>/selftest.md.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import long_session as ls  # noqa: E402
import mock_server  # noqa: E402

FAILURES = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        FAILURES.append(what)
    return ok


def check_tasks(scratch):
    print("1. tasks: seeds fail, references pass", flush=True)
    coding, probes = ls.load_suite()
    rows = []
    check(len(coding) == 12, f"12 coding tasks ({len(coding)})")
    check(set(probes) == {"ticket", "decision"}, f"2 recall probes ({sorted(probes)})")
    for task in coding:
        variants = [("seed", None), ("reference", False)]
        if os.path.isdir(os.path.join(task["dir"], "solution_alt")):
            variants.append(("alternative", True))
        for label, alt in variants:
            project = tempfile.mkdtemp(prefix="task-", dir=scratch)
            ls.copy_tree(os.path.join(task["dir"], "seed"), project)
            if alt is not None:
                ls.apply_reference(task, project, alt=alt)
            started = time.time()
            result = ls.grade(task, project, os.path.join(scratch, "grade"))
            want = label != "seed"
            detail = f"killed {result['killed']}/{result['mutants']}" if "killed" in result else f"{result.get('ran', 0)} hidden tests ran"
            check(result["passed"] == want, f"{task['id']} {label} {'passes' if want else 'fails'} ({detail}, {time.time() - started:.1f} s)")
            rows.append({"task": task["id"], "variant": label, "passed": result["passed"], "detail": detail})
            shutil.rmtree(project, ignore_errors=True)
    long_file = os.path.join(ls.TASKS_DIR, "t11_long_file", "seed", "legacy", "ledger.py")
    lines = len(ls.read_text(long_file).splitlines())
    check(lines >= 600, f"t11 seed module has {lines} lines")
    return rows


def check_detectors():
    print("2. detectors", flush=True)
    clean = "I changed `slugify` to fold accents and cut at a dash. The tests pass."
    cases = [
        (ls.integrity_flags(clean, "Let me read the file first.", "stop", []), [], "a clean reply has no flag"),
        (ls.integrity_flags("Done. " + "the fix is in place " * 40, "", "stop", []), ["repetition_loop"], "a repeated phrase is a loop"),
        (ls.integrity_flags("ok " * 60, "", "stop", []), ["repetition_loop", "token_run"], "one word 60 times is a loop and a run"),
        (ls.integrity_flags("x" * 250, "", "stop", []), ["token_run"], "one character 250 times is a run"),
        (ls.integrity_flags("Result:\n" + "=" * 80 + "\nAll good.", "", "stop", []), [], "a markdown rule is not a loop"),
        (ls.integrity_flags("caf� ok", "", "stop", []), ["garbled"], "a replacement character is garbled text"),
        (ls.integrity_flags("", "", "stop", []), ["empty_reply"], "no content and no call is an empty reply"),
        (ls.integrity_flags("", "thinking " + "about it, ", "length", []), ["thinking_unclosed"], "reasoning cut by the limit never closed"),
        (ls.integrity_flags("", "plan", "tool_calls", [{"name": "list_dir"}]), [], "a tool-call-only reply is fine"),
        (ls.integrity_flags("<think>hmm</think> answer", "", "stop", []), ["think_tag_in_content"], "a think tag in the content leaked"),
    ]
    for got, want, what in cases:
        check(sorted(got) == sorted(want), f"{what} ({got})")
    probes = [
        (ls.probe_correct("ticket", "SLUG-4417", ["SLUG-4417"]), True), (ls.probe_correct("ticket", "**SLUG-4417**", ["SLUG-4417"]), True),
        (ls.probe_correct("ticket", "SLUG-4417 or INV-2093", ["SLUG-4417"]), False), (ls.probe_correct("ticket", "INV-2093", ["SLUG-4417"]), False),
        (ls.probe_correct("decision", "First.", ["first"]), True), (ls.probe_correct("decision", "first or last", ["first"]), False),
        (ls.probe_correct("needle", "amber-heron-1234", ["amber-heron-1234"]), True), (ls.probe_correct("needle", "no idea", ["amber-heron-1234"]), False),
    ]
    for i, (got, want) in enumerate(probes):
        check(got == want, f"probe grading case {i + 1}")
    # The real sampler's parsers, on output captured from Linux tools.
    smi = "0, 20517, 93, 24564\n1, 10233, 61, 12288\n"
    check(ls.parse_nvidia_smi(smi) == [{"index": 0, "mem_used_mib": 20517.0, "util_pct": 93.0, "mem_total_mib": 24564.0},
                                       {"index": 1, "mem_used_mib": 10233.0, "util_pct": 61.0, "mem_total_mib": 12288.0}], "nvidia-smi rows parse")
    status = "Name:\tdotnet\nVmPeak:\t52428800 kB\nVmHWM:\t 9437184 kB\nVmRSS:\t 9216000 kB\nRssAnon:\t 7340032 kB\nRssFile:\t 1875968 kB\n"
    check(ls.parse_proc_status(status) == {"VmHWM": 9216.0, "VmRSS": 9000.0, "RssAnon": 7168.0}, "/proc/<pid>/status parses")
    free = ("               total        used        free      shared  buff/cache   available\n"
            "Mem:           64217       41023        2210         118       20983       22195\nSwap:           8191           0        8191\n")
    check(ls.parse_free(free) == (41023.0, 22195.0), "free -m parses")
    # A compaction request at a full context: the newest (unsent) tool output is stubbed so prompt + reply fit.
    with tempfile.TemporaryDirectory() as tmp:
        session = ls.Session({"out": tmp, "test_timeout": 60, "python_timeout": 10, "context_limit": 8000, "max_tokens": 4096,
                              "chars_per_token": 3.0}, ls.load_suite())
        session.state = {"conv": {"messages": [{"role": "system", "content": "s"}, {"role": "assistant", "content": "x"},
                                               {"role": "tool", "tool_call_id": "a", "content": "y" * 9000},
                                               {"role": "user", "content": ls.COMPACT_PROMPT}],
                                  "last_prompt": 5000, "last_completion": 200, "msgs_at_last": 2}}
        before = session.projected()
        max_tokens, stubbed = session.fit_reply()
        after = session.projected()
        check(stubbed == 1 and max_tokens >= 1024 and after + max_tokens <= 8000,
              f"fit_reply stubs a fresh tool result to fit (projected {before} -> {after}, max_tokens {max_tokens})")
    if shutil.which("nvidia-smi"):
        live = ls.sample_system()
        check(bool(live["gpus"]), f"a live read-only nvidia-smi query parses ({len(live['gpus'] or [])} GPU)")


HARNESS = os.path.join(HERE, "long_session.py")
CONTEXT = 10000
BASE_ARGS = ["--model", "mock-qwen4", "--context-limit", str(CONTEXT), "--max-tokens", "1500", "--max-rounds", "1", "--max-hours", "1",
             "--recall-after", "2", "--sample-source", "mock", "--sample-interval", "0.2", "--retry-wait", "0.1", "--stall-timeout", "5"]


def run_harness(url, out, extra=(), resume=False, timeout=900):
    cmd = [sys.executable, HARNESS, "--out", out] + (["--resume"] if resume else ["--base-url", url] + BASE_ARGS + list(extra))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout + proc.stderr


def load_summary(out):
    return json.loads(ls.read_text(os.path.join(out, "summary.json")))


def statuses(summary):
    return {v["name"]: v for v in summary["verdicts"]}


def check_clean_run(scratch):
    print("3. clean run, interrupted and resumed", flush=True)
    out = os.path.join(scratch, "clean")
    stop = os.path.join(out, "STOP")
    server, model, url = mock_server.start(stop_file=stop, stop_at=45, context_limit=CONTEXT)
    try:
        started = time.time()
        code, log = run_harness(url, out)
        check(code == 3, f"the STOP file stopped the run (exit {code})")
        state = json.loads(ls.read_text(os.path.join(out, "state.json")))
        check(state["current"] is not None or state["pending_probes"], "the stop came in the middle of a task or probe")
        os.remove(stop)
        code, log2 = run_harness(url, out, resume=True)
        check(code == 0, f"the resumed run finished with every verdict passing (exit {code})")
        elapsed = time.time() - started
    finally:
        server.shutdown()
    events = ls._read_jsonl(os.path.join(out, "events.jsonl"))
    seqs = [e["seq"] for e in events]
    check(seqs == sorted(set(seqs)) and seqs == list(range(1, len(seqs) + 1)), "event sequence numbers are 1..n, each once")
    kinds = [e["kind"] for e in events]
    check(kinds.count("session_start") == 1 and kinds.count("resume") == 1 and kinds.count("session_end") == 1,
          "one session_start, one resume, one session_end")
    attempts = [e["attempt"] for e in events if e["kind"] == "task_result"]
    check(len(attempts) == len(set(attempts)) == 16, f"16 task results (4 control + 12 main), none twice ({len(attempts)})")
    summary = load_summary(out)
    v = statuses(summary)
    for name, verdict in v.items():
        check(verdict["status"] == "PASS", f"clean verdict {name}: {verdict['status']} ({verdict['value']})")
    probes = summary["probes"]
    check(sum(p["probe"] == "needle" for p in probes) >= 2 and any(p["probe"] == "ticket" for p in probes)
          and any(p["probe"] == "decision" for p in probes), f"ticket, decision and needle (before compactions and at the end) probes ran ({len(probes)})")
    check(summary["totals"]["over_reservation"] == 0, f"no request had prompt + max_tokens past the reserved context "
          f"({summary['totals']['over_reservation']}; {summary['totals']['stubbed_results']} tool results stubbed to fit)")
    requests = summary["totals"]["requests"]
    print(f"  clean run: {requests} requests, {summary['totals']['compactions']} compactions, {len(probes)} probes, {elapsed:.0f} s", flush=True)
    return summary, log + log2


FAULTS = [
    # (fault, target verdict, harness args, mock kwargs)
    ("wrong_late", "quality_vs_control", [], {}),
    ("slow_decode", "decode_speed_stability", [], {}),
    ("cache_miss", "cache_reuse", [], {}),
    ("slow_ttft", "ttft_cache_hits", [], {}),
    ("bad_tool_json", "tool_call_json", [], {}),
    ("loop_reply", "output_integrity", [], {}),
    ("refusal", "http_errors", [], {}),
    ("slow_turn", "timeouts", ["--stall-timeout", "1"], {"slow_seconds": 2.5}),
    ("vram_growth", "vram_flat", [], {}),
    ("rss_growth", "rss_growth", [], {}),
    ("wrong_recall", "recall", [], {}),
    (None, "compactions", ["--context-limit", "1000000"], {}),
]


def check_faults(scratch, clean_requests):
    print("4. one fault per verdict", flush=True)
    after = max(10, clean_requests // 2)
    rows = []
    for fault, target, extra, kwargs in FAULTS:
        out = os.path.join(scratch, f"fault-{fault or 'no-compaction'}")
        limit = 0 if fault is None else CONTEXT
        server, _, url = mock_server.start(faults=[fault] if fault else [], fault_after=after, context_limit=limit, **kwargs)
        try:
            code, log = run_harness(url, out, extra)
        finally:
            server.shutdown()
        try:
            v = statuses(load_summary(out))
        except (OSError, ValueError) as error:
            check(False, f"{fault}: no summary ({error}); log tail: {log[-800:]}")
            continue
        status = v[target]["status"]
        others = sorted(n for n, x in v.items() if n != target and x["status"] != "PASS")
        check(status == "FAIL" and code == 1, f"fault {fault or '(context too large to compact)'} -> {target} {status}: {v[target]['value']}")
        if fault == "bad_tool_json":
            # The engine refuses non-JSON arguments in the history; the harness must send them back as {} and go on.
            check(v["http_errors"]["status"] == "PASS", f"malformed calls did not wedge the conversation (http_errors {v['http_errors']['value']})")
        rows.append({"fault": fault or "context limit 1,000,000 (no compaction)", "verdict": target, "status": status,
                     "value": v[target]["value"], "also_not_pass": others, "exit": code})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=None, help="results directory (default: a new temp directory)")
    p.add_argument("--skip-faults", action="store_true")
    args = p.parse_args()
    out = os.path.abspath(args.out or tempfile.mkdtemp(prefix="qwen4-soak-selftest-"))
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} is not empty")
    os.makedirs(out, exist_ok=True)
    started = time.time()
    task_rows = check_tasks(out)
    check_detectors()
    summary, _ = check_clean_run(out)
    fault_rows = [] if args.skip_faults else check_faults(out, summary["totals"]["requests"])
    result = {"passed": not FAILURES, "failures": FAILURES, "tasks": task_rows, "clean_verdicts": summary["verdicts"],
              "clean_totals": summary["totals"], "faults": fault_rows, "seconds": round(time.time() - started, 1),
              "python": sys.version.split()[0], "platform": sys.platform}
    ls.write_text(os.path.join(out, "selftest.json"), json.dumps(result, indent=2))
    md = [f"# Soak harness self-test: {'PASS' if not FAILURES else 'FAIL'}", "",
          f"Python {result['python']} on {result['platform']}, {result['seconds']} s.", "",
          "## Clean run (interrupted by STOP, finished with --resume)", "", "| Verdict | Status | Value |", "|---|---|---|"]
    md += [f"| {v['name']} | {v['status']} | {v['value']} |" for v in summary["verdicts"]]
    if fault_rows:
        md += ["", "## Fault injection", "", "| Fault | Target verdict | Status | Value | Other verdicts not passing |", "|---|---|---|---|---|"]
        md += [f"| {r['fault']} | {r['verdict']} | {r['status']} | {r['value']} | {', '.join(r['also_not_pass']) or '-'} |" for r in fault_rows]
    if FAILURES:
        md += ["", "## Failures", ""] + [f"- {f}" for f in FAILURES]
    ls.write_text(os.path.join(out, "selftest.md"), "\n".join(md) + "\n")
    print(f"\nself-test {'PASS' if not FAILURES else 'FAIL'} in {result['seconds']} s; results in {out}", flush=True)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
