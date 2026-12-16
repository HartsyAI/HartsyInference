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
import re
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
        max_tokens, stubbed = session.fit_reply(2048)
        after = session.projected()
        check(stubbed == 1 and max_tokens >= 1024 and after + max_tokens <= 8000,
              f"fit_reply stubs a fresh tool result to fit (projected {before} -> {after}, max_tokens {max_tokens})")
        # The compaction budget with the box defaults: the turn that crosses the trigger has its full reply, then three probes
        # and the summary request, each question plus its whole reply, still fit the reservation.
        session.cfg.update({"context_limit": 32768, "max_tokens": 4096, "compact_at": 0.9, "probe_max_tokens": 256, "summary_max_tokens": 2048})
        soft = session.soft_limit()
        end = soft + 4096 + session.compaction_reserve()
        check(session.compaction_reserve() == 3 * (256 + ls.PROBE_QUESTION_TOKENS) + ls.PROBE_QUESTION_TOKENS + 2048,
              "with --probe-thinking off every probe keeps its whole 256-token budget in the reserve")
        check(end <= 32768, f"compaction budget at 32,768 / 4,096, probes thinking off: trigger {soft:.0f} ({soft / 32768:.0%}), worst end {end:.0f} <= 32,768")
        session.cfg.update({"probe_max_tokens": 3072, "summary_max_tokens": 3072})
        soft = session.soft_limit()
        # The needle and the summary keep 3,072 tokens each; the ticket and decision probes at least 1,024 each.
        end = soft + 4096 + (3072 + ls.PROBE_QUESTION_TOKENS) + 2 * (1024 + ls.PROBE_QUESTION_TOKENS) + 3072 + ls.PROBE_QUESTION_TOKENS
        check(end <= 32768, f"compaction budget with the default --probe-thinking same: trigger {soft:.0f} ({soft / 32768:.0%}), worst end {end:.0f} <= 32,768")
    # Dropped calls (the engine's parser discards a malformed Qwen4 call; markup is what shows).
    for text, finish, want in [("<tool_call>\n<function=write_file>\n<parameter=path>", "stop", True),
                               ('{"name": "read_file", "arguments": {"path": "x"}}', "stop", True),
                               ("", "tool_calls", True), ("Done, the tests pass.", "stop", False),
                               ("The function `parse_when` returns UTC.", "stop", False)]:
        check(ls.suspected_dropped_call(text, [], finish) == want, f"dropped-call detector on {text[:30]!r}/{finish}: {want}")
    # Truncated tool calls: a task turn out of max_tokens with no call and empty content, or with an unclosed call header.
    for args, want, what in [
            (("task", "length", 4096, 4096, 0, 0), True, "empty content at max_tokens"),
            (("task", "length", 4095, 4096, 0, 0), True, "one token short of max_tokens (counting slack)"),
            (("task", "length", 4096, 4096, 0, 120), False, "real content is judged as before"),
            (("task", "length", 4096, 4096, 1, 0), False, "a closed tool call is judged as before"),
            (("task", "stop", 4096, 4096, 0, 0), False, "a stop finish is not a truncation"),
            (("probe", "length", 3072, 3072, 0, 0), False, "a probe cut is probe_truncated, not this"),
            (("task", "length", 900, 4096, 0, 0), False, "length below max_tokens with nothing is not this")]:
        check(ls.tool_call_truncated(*args) == want, f"truncated-call classifier: {what}")
    partial = "<tool_call>\n<function=write_file>\n<parameter=path>\nx.py\n<parameter=content>\nimport os\n"
    check(ls.unclosed_call_markup(partial) and ls.tool_call_truncated("task", "length", 100, 4096, 0, len(partial), True),
          "an unclosed call header in the content (the engine's coming fix) is a truncated call")
    check(not ls.unclosed_call_markup("<tool_call>\n<function=x>\n</function>\n</tool_call>"), "a closed call header is not unclosed")
    # The box defaults: an early task turn gets the full 12,288; the trigger keeps 8,192 plus the end-of-conversation reserve.
    with tempfile.TemporaryDirectory() as tmp:
        session = ls.Session({"out": tmp, "test_timeout": 60, "python_timeout": 10, "context_limit": 32768, "max_tokens": 12288,
                              "min_task_reply": 8192, "compact_at": 0.9, "probe_max_tokens": 3072, "summary_max_tokens": 3072,
                              "chars_per_token": 3.0}, ls.load_suite())
        soft = session.soft_limit()
        end = soft + 8192 + session.compaction_reserve()
        check(end <= 32768, f"compaction budget at 32,768 with max_tokens 12,288 / min task reply 8,192: trigger {soft:.0f} "
                            f"({soft / 32768:.0%}), worst end {end:.0f} <= 32,768")
    check_memory_shapes()
    # Model code is bounded: output capped, wall time, memory (POSIX only).
    with tempfile.TemporaryDirectory() as tmp:
        ws = ls.Workspace(tmp, test_timeout=10, python_timeout=4)
        started = time.time()
        out = ws.run_python("while True:\n    print('x' * 1000)\n")
        check("more than 1024 KiB" in out and len(out) < 70000 and time.time() - started < 15,
              f"an output flood is killed and capped ({len(out)} chars kept, {time.time() - started:.1f} s)")
        started = time.time()
        out = ws.run_python("import time\ntime.sleep(60)\n")
        check("killed after 4" in out and time.time() - started < 15, f"a snippet past its timeout is killed ({time.time() - started:.1f} s)")
        if os.name == "posix":
            out = ws.run_python("x = bytearray(6 * 1024 ** 3)\nprint('allocated')\n")
            check("MemoryError" in out and "allocated" not in out, "RLIMIT_AS stops a 6 GiB allocation")
        else:
            print("  skip RLIMIT_AS check: no resource module on this platform (runs on the Linux box)", flush=True)
    if shutil.which("nvidia-smi"):
        live = ls.sample_system()
        check(bool(live["gpus"]), f"a live read-only nvidia-smi query parses ({len(live['gpus'] or [])} GPU)")


HARNESS = os.path.join(HERE, "long_session.py")


def three_hours(rss, gpu1, gpu0=None, minutes=180, every_s=10):
    """Readings every 10 s over `minutes`, like the box sampler; the shapes are functions of minutes."""
    out = []
    for k in range(int(minutes * 60 / every_s) + 1):
        m = k * every_s / 60.0
        out.append({"t": k * every_s, "seq": k, "rss_anon_mib": rss(m), "rss_mib": rss(m) + 1500,
                    "gpus": [{"index": 0, "mem_used_mib": gpu0(m) if gpu0 else 20000.0}, {"index": 1, "mem_used_mib": gpu1(m)}]})
    return out


def check_memory_shapes():
    """The memory verdicts on the shapes the S3 run and its review described, then on 120 seeded random oscillations."""
    import math
    import random
    th = dict(ls.DEFAULT_THRESHOLDS)

    def run(samples):
        verdicts, judged = ls.memory_verdicts(samples, th, [])
        return {v["name"]: v for v in verdicts}, judged

    def s3_rss(m, period=37.0, phase=0.0):
        return 4900 + 1800 * min(m, 45) / 45 + (800 * math.sin(2 * math.pi * m / period + phase) if m > 45 else 0)

    def s3_gpu1(m):   # +416 MiB early, then +64 MiB at 90 and at 135 minutes (allocator high-water steps)
        return 7625 + 104 * sum(1 for step in (10, 20, 30, 40) if m >= step) + 64 * sum(1 for step in (90, 135) if m >= step)

    def s3_gpu0(m):   # the 4090: flat, a +-40 MiB wobble with a 94-minute period
        return 20000 + 40 * math.sin(2 * math.pi * m / 94)

    cases = [
        ("S3 plateau: RssAnon climbs 45 min then +-800 MiB; GPU 1 +416 MiB early, +64 MiB at 90 and 135 min",
         three_hours(s3_rss, s3_gpu1, s3_gpu0), "PASS", "PASS"),
        ("the same plateau plus a steady +300 MiB/h RSS leak",
         three_hours(lambda m: s3_rss(m) + 300 * m / 60, s3_gpu1, s3_gpu0), "FAIL", "PASS"),
        ("the same plateau plus a steady +100 MiB/h VRAM leak on GPU 1",
         three_hours(s3_rss, lambda m: s3_gpu1(m) + 100 * m / 60, s3_gpu0), "PASS", "FAIL"),
        ("a steady +100 MiB/h VRAM leak alone, no steps",
         three_hours(lambda m: 6700.0, lambda m: 8000 + 100 * m / 60), "PASS", "FAIL"),
    ]
    for name, samples, want_rss, want_vram in cases:
        got, _ = run(samples)
        check(got["rss_growth"]["status"] == want_rss and got["vram_flat"]["status"] == want_vram,
              f"memory: {name}: rss {got['rss_growth']['status']} (want {want_rss}), vram {got['vram_flat']['status']} (want {want_vram}); "
              f"{got['rss_growth']['value'].split(';')[0]}; {got['vram_flat']['value'].split('; ')[1 if len(got['vram_flat']['value'].split('; ')) > 1 else 0].split(';')[0]}")
    # 120 seeded random plateaus: a climb of random height in the first 45 min, then a sine of random period (5 to 60
    # minutes, at most a third of the run), phase and amplitude (up to +-900 MiB) with a second harmonic and +-30 MiB of
    # noise. None may fail; the same shapes with a +300 MiB/h leak must all fail.
    rng = random.Random(1862)
    false_fail, missed, plateau_growth, leak_growth = [], [], [], []

    def growth(v):
        return float(re.search(r"\(([+-]\d+)\)", v["value"]).group(1))
    for case in range(120):
        height, period, phase = rng.uniform(1000, 2500), rng.uniform(5, 60), rng.uniform(0, 2 * math.pi)
        amp, harm, noise_seed = rng.uniform(200, 900), rng.uniform(0, 0.15), rng.randrange(10 ** 6)
        noise = random.Random(noise_seed)

        def shape(m, leak=0.0):
            wave = amp * (math.sin(2 * math.pi * m / period + phase) + harm * math.sin(4 * math.pi * m / period + phase)) / (1 + harm)
            return 5000 + height * min(m, 45) / 45 + (wave if m > 45 else 0) + noise.uniform(-30, 30) + leak * m / 60
        got, _ = run(three_hours(shape, lambda m: 8000.0))
        plateau_growth.append(growth(got["rss_growth"]))
        if got["rss_growth"]["status"] != "PASS":
            false_fail.append((round(period, 1), got["rss_growth"]["value"].split(";")[0]))
        got, _ = run(three_hours(lambda m: shape(m, 300.0), lambda m: 8000.0))
        leak_growth.append(growth(got["rss_growth"]))
        if got["rss_growth"]["status"] != "FAIL":
            missed.append((round(period, 1), got["rss_growth"]["value"].split(";")[0]))
    check(not false_fail, f"120 random RSS plateaus (periods 5-60 min, amplitude up to +-900 MiB): {len(false_fail)} false fails, "
                          f"largest high-water growth {max(plateau_growth):+.0f} MiB (limit {th['rss_highwater_growth_mib']:.0f}) {false_fail[:3]}")
    check(not missed, f"the same 120 shapes plus a +300 MiB/h leak: {len(missed)} missed, smallest growth {min(leak_growth):+.0f} MiB {missed[:3]}")
    # Reported, not asserted: oscillations slower than a third of the run, which the thirds cannot judge.
    slow = 0
    for case in range(24):
        period, phase = 60 + case * 2.5, case * 0.7
        got, _ = run(three_hours(lambda m: 6000 + 800 * math.sin(2 * math.pi * m / period + phase), lambda m: 8000.0))
        slow += got["rss_growth"]["status"] == "FAIL"
    print(f"  info {slow} of 24 oscillations with periods of 60-120 min (longer than a third of a 3-hour run) read FAIL: "
          "a run must be at least three periods long to judge such an oscillation", flush=True)
    # Too short to judge: 10 minutes of flat, noisy readings, and a 3-hour plan that stopped at 45 minutes.
    jitter = random.Random(5)
    for name, samples in [("10 minutes of flat readings", three_hours(lambda m: 6700 + jitter.uniform(-20, 20), lambda m: 8000 + jitter.uniform(-6, 6), minutes=10)),
                          ("a run that stopped at 45 minutes, still climbing", three_hours(s3_rss, s3_gpu1, s3_gpu0, minutes=45)),
                          ("too few readings per third (one every 5 minutes)", three_hours(s3_rss, s3_gpu1, s3_gpu0, every_s=300))]:
        got, judged = run(samples)
        check(got["rss_growth"]["status"] == "NO DATA" and got["vram_flat"]["status"] == "NO DATA" and not judged,
              f"memory NO DATA for {name}: {got['rss_growth']['value'][:90]}")
CONTEXT = 12000
BASE_ARGS = ["--model", "mock-qwen4", "--context-limit", str(CONTEXT), "--max-tokens", "1500", "--min-task-reply", "1500",
             "--probe-max-tokens", "128", "--summary-max-tokens", "1024", "--max-rounds", "1", "--max-hours", "1",
             "--recall-after", "2", "--sample-source", "mock", "--sample-interval", "0.05", "--retry-wait", "0.1", "--stall-timeout", "5"]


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
    check(summary["mode_switches"]["count"] == 0, f"the default --probe-thinking same never switches the thinking mode "
          f"({summary['mode_switches']['count']} switches)")
    check(summary["totals"]["over_reservation"] == 0, f"no request had prompt + max_tokens past the reserved context "
          f"({summary['totals']['over_reservation']}; {summary['totals']['stubbed_results']} tool results stubbed to fit)")
    requests = summary["totals"]["requests"]
    print(f"  clean run: {requests} requests, {summary['totals']['compactions']} compactions, {len(probes)} probes, {elapsed:.0f} s", flush=True)
    return summary, log + log2


FAULTS = [
    # (label, mock fault, target verdict, expected exit, verdicts allowed to be off as a direct consequence, harness args,
    #  mock kwargs, fault_after as a share of the clean run's requests)
    ("wrong_late", "wrong_late", "quality_vs_control", 1, [], [], {}, 0.5),
    ("slow_decode", "slow_decode", "decode_speed_stability", 1, [], [], {}, 0.5),
    # No turn reuses the cache, so there is no cache-hit turn to time.
    ("cache_miss", "cache_miss", "cache_reuse", 1, ["ttft_cache_hits"], [], {}, 0.5),
    ("slow_ttft", "slow_ttft", "ttft_cache_hits", 1, [], [], {}, 0.5),
    # A call that does not run leaves a task unsolved, which can land on a late control task.
    ("bad_tool_json", "bad_tool_json", "tool_call_json", 1, ["quality_vs_control"], [], {}, 0.5),
    ("dropped_call", "dropped_call", "tool_call_json", 1, ["quality_vs_control"], [], {}, 0.5),
    ("loop_reply", "loop_reply", "output_integrity", 1, [], [], {}, 0.5),
    ("refusal", "refusal", "http_errors", 1, [], [], {}, 0.5),
    ("slow_turn", "slow_turn", "timeouts", 1, [], ["--stall-timeout", "1"], {"slow_seconds": 2.5}, 0.5),
    ("vram_leak", "vram_leak", "vram_flat", 1, [], [], {}, 0.5),
    ("rss_leak", "rss_leak", "rss_growth", 1, [], [], {}, 0.5),
    # One call cut with empty content, one with the unclosed call as text: 2 of about 90 task turns, over 1%.
    ("truncated_call", "truncated_call", "budget_truncation", 1, [], [], {}, 0.5),
    # A task whose every turn is cut: stopped after 3 as a failed task (which can be a late control task).
    ("spiral", "spiral", "budget_truncation", 1, ["quality_vs_control"], [], {}, 0.5),
    ("wrong_recall", "wrong_recall", "recall", 1, [], [], {}, 0.5),
    # Without a compaction there are no late attempts to compare with the control arm.
    ("context limit 1,000,000 (no compaction)", None, "compactions", 1, ["quality_vs_control"], ["--context-limit", "1000000"], {"context_limit": 0}, 0.5),
    # The run stops early, so the verdicts that need a whole session read NO DATA or FAIL.
    ("server_dies", "server_dies", "server_alive", 4, None, ["--max-consecutive-errors", "6"], {}, 0.5),
]


def check_faults(scratch, clean_requests):
    print("4. one fault per verdict", flush=True)
    rows = []
    for label, fault, target, want_exit, allowed, extra, kwargs, share in FAULTS:
        out = os.path.join(scratch, "fault-" + (fault or "no-compaction"))
        mock_args = dict({"context_limit": CONTEXT}, **kwargs)
        server, _, url = mock_server.start(faults=[fault] if fault else [], fault_after=max(10, int(clean_requests * share)), **mock_args)
        try:
            code, log = run_harness(url, out, extra)
        finally:
            server.shutdown()
        try:
            v = statuses(load_summary(out))
        except (OSError, ValueError) as error:
            check(False, f"{label}: no summary ({error}); log tail: {log[-800:]}")
            continue
        status = v[target]["status"]
        others = sorted(n for n, x in v.items() if n != target and x["status"] != "PASS")
        check(status == "FAIL" and code == want_exit, f"fault {label} -> {target} {status} (exit {code}): {v[target]['value']}")
        if allowed is not None:
            stray = [n for n in others if n not in allowed]
            check(not stray, f"fault {label} leaves the other verdicts passing (not passing: {others or 'none'}; allowed: {allowed or 'none'})")
        if fault == "spiral":
            events = ls._read_jsonl(os.path.join(out, "events.jsonl"))
            stopped = [e for e in events if e["kind"] == "task_result" and e["reason"] == "truncation_spiral"]
            finished = any(e["kind"] == "session_end" for e in events)
            after = [e for e in events if e["kind"] == "task_result" and stopped and e["seq"] > stopped[0]["seq"]]
            check(len(stopped) == 1 and not stopped[0]["passed"] and finished and after,
                  f"the spiral stopped one task as failed after 3 cut turns and the session went on ({len(after)} tasks after it)")
        if fault == "bad_tool_json":
            # The engine refuses non-JSON arguments in the history; the harness must send them back as {} and go on.
            check(v["http_errors"]["status"] == "PASS", f"malformed calls did not wedge the conversation (http_errors {v['http_errors']['value']})")
        rows.append({"fault": label, "verdict": target, "status": status, "value": v[target]["value"], "also_not_pass": others, "exit": code})
    return rows


def check_guards(scratch):
    """Behaviours that are not verdicts: each is shown to trigger."""
    print("5. guards", flush=True)
    rows = []
    # The S3 memory shape (RssAnon plateau after a climb, GPU 1 allocator steps) must not fail.
    out = os.path.join(scratch, "guard-warmup")
    server, _, url = mock_server.start(faults=["memory_plateau"], context_limit=CONTEXT)
    try:
        code, _ = run_harness(url, out)
    finally:
        server.shutdown()
    v = statuses(load_summary(out))
    ok = v["vram_flat"]["status"] == "PASS" and v["rss_growth"]["status"] == "PASS"
    check(ok, f"growth during the warm-up only passes: vram {v['vram_flat']['value']}; rss {v['rss_growth']['value']}")
    rows.append({"guard": "S3 memory plateau (memory_plateau)", "expected": "vram_flat and rss_growth PASS",
                 "got": f"{v['vram_flat']['status']} / {v['rss_growth']['status']}", "ok": ok})
    # A thinking-mode switch inside a conversation (probes with thinking off after thinking task turns): the mock, like the
    # engine, starts the prompt with the reasoning mode, so the switch re-prefills everything. It must be counted as a mode
    # switch, not as a reuse loss.
    out = os.path.join(scratch, "guard-thinking-switch")
    server, _, url = mock_server.start(context_limit=CONTEXT)
    try:
        code, _ = run_harness(url, out, ["--probe-thinking", "off"])
    finally:
        server.shutdown()
    s_switch = load_summary(out)
    v = statuses(s_switch)
    ms = s_switch["mode_switches"]
    ok = v["cache_reuse"]["status"] == "PASS" and ms["count"] > 0 and ms["median_reuse"] < 0.5
    check(ok, f"a thinking switch is a mode switch, not a reuse loss: {ms['count']} switches (median reuse {ms['median_reuse']}), "
              f"cache_reuse {v['cache_reuse']['status']}")
    rows.append({"guard": "thinking switch (--probe-thinking off)", "expected": "cache_reuse PASS, switches counted",
                 "got": f"cache_reuse {v['cache_reuse']['status']}, {ms['count']} switches, TTFT median {ms['median_ttft_ms']} ms", "ok": ok})
    # The same switches plus a real reuse loss: still a FAIL.
    out = os.path.join(scratch, "guard-switch-and-miss")
    server, _, url = mock_server.start(faults=["cache_miss"], context_limit=CONTEXT)
    try:
        code, _ = run_harness(url, out, ["--probe-thinking", "off"])
    finally:
        server.shutdown()
    v = statuses(load_summary(out))
    ok = v["cache_reuse"]["status"] == "FAIL"
    check(ok, f"a real reuse loss still fails beside the switches: cache_reuse {v['cache_reuse']['status']}")
    rows.append({"guard": "thinking switch + cache_miss", "expected": "cache_reuse FAIL", "got": f"cache_reuse {v['cache_reuse']['status']}", "ok": ok})
    # --rescore: the verdicts recomputed offline from an events file; it must not touch the run's own summary.
    switch_dir = os.path.join(scratch, "guard-thinking-switch")
    before = ls.read_text(os.path.join(switch_dir, "summary.json"))
    proc = subprocess.run([sys.executable, HARNESS, "--rescore", os.path.join(switch_dir, "events.jsonl")], capture_output=True, text=True, timeout=120)
    rescored = json.loads(ls.read_text(os.path.join(switch_dir, "summary-rescored.json")))
    ok = (proc.returncode == 0 and rescored["verdicts"] == s_switch["verdicts"] and rescored["mode_switches"]["count"] == ms["count"]
          and ls.read_text(os.path.join(switch_dir, "summary.json")) == before)
    check(ok, f"--rescore reproduces the verdicts from events.jsonl (exit {proc.returncode})")
    rows.append({"guard": "--rescore <events.jsonl>", "expected": "same verdicts, run summary untouched", "got": f"exit {proc.returncode}", "ok": ok})
    # The same file as the merged harness wrote it before thinking_off existed on every record: it still rescores (those
    # records count as thinking on, so the switches then read as reuse losses).
    legacy = os.path.join(scratch, "guard-rescore-legacy")
    os.makedirs(legacy)
    rows_in = [json.loads(line) for line in ls.read_text(os.path.join(switch_dir, "events.jsonl")).splitlines()]
    for r in rows_in:
        r.pop("thinking_off", None)
    ls.write_text(os.path.join(legacy, "events.jsonl"), "".join(json.dumps(r) + "\n" for r in rows_in))
    shutil.copyfile(os.path.join(switch_dir, "samples.jsonl"), os.path.join(legacy, "samples.jsonl"))
    proc = subprocess.run([sys.executable, HARNESS, "--rescore", os.path.join(legacy, "events.jsonl")], capture_output=True, text=True, timeout=120)
    ok = os.path.exists(os.path.join(legacy, "summary-rescored.json")) and proc.returncode in (0, 1)
    check(ok, f"--rescore reads a file without thinking_off (exit {proc.returncode})")
    rows.append({"guard": "--rescore of records without thinking_off", "expected": "rescored, no crash", "got": f"exit {proc.returncode}", "ok": ok})
    # Probe and needle replies cut by max_tokens inside their reasoning: flagged probe_truncated and left unscored, so
    # neither recall nor output_integrity fails on a harness budget.
    out = os.path.join(scratch, "guard-truncated-probes")
    server, _, url = mock_server.start(faults=["truncate_probes"], context_limit=CONTEXT)
    try:
        code, _ = run_harness(url, out)
    finally:
        server.shutdown()
    st = load_summary(out)
    v = statuses(st)
    n_trunc = sum(1 for p in st["probes"] if p["truncated"])
    ok = (n_trunc > 0 and v["recall"]["status"] != "FAIL" and v["output_integrity"]["status"] == "PASS"
          and "probe_truncated" in v["output_integrity"]["detail"])
    check(ok, f"truncated probes are flagged, not failed: {n_trunc} truncated, recall {v['recall']['status']}, "
              f"output_integrity {v['output_integrity']['status']}")
    rows.append({"guard": "probe replies cut inside their reasoning (truncate_probes)", "expected": "probe_truncated, recall not FAIL, integrity PASS",
                 "got": f"{n_trunc} truncated, recall {v['recall']['status']}, integrity {v['output_integrity']['status']}", "ok": ok})
    # --rescore of an S3-format file: before the classification existed, a cut call was recorded as thinking_unclosed /
    # empty_reply with no tool_call_truncated field; the new logic must reclassify it and print both verdict sets.
    src = os.path.join(scratch, "fault-truncated_call")
    legacy = os.path.join(scratch, "guard-rescore-s3")
    os.makedirs(legacy)
    rows_in = [json.loads(line) for line in ls.read_text(os.path.join(src, "events.jsonl")).splitlines()]
    cut = 0
    for r in rows_in:
        if r.get("tool_call_truncated"):
            cut += 1
            r["integrity"] = ["thinking_unclosed"] if cut % 2 else ["empty_reply"]
        r.pop("tool_call_truncated", None)
        r.pop("unclosed_call_markup", None)
    ls.write_text(os.path.join(legacy, "events.jsonl"), "".join(json.dumps(r) + "\n" for r in rows_in))
    shutil.copyfile(os.path.join(src, "samples.jsonl"), os.path.join(legacy, "samples.jsonl"))
    old = load_summary(src)
    for v in old["verdicts"]:
        if v["name"] == "output_integrity":
            v["status"] = "FAIL"            # what the old harness said about these replies
    ls.write_text(os.path.join(legacy, "summary.json"), json.dumps(old))
    proc = subprocess.run([sys.executable, HARNESS, "--rescore", os.path.join(legacy, "events.jsonl")], capture_output=True, text=True, timeout=120)
    new = statuses(json.loads(ls.read_text(os.path.join(legacy, "summary-rescored.json"))))
    ok = (cut >= 2 and new["budget_truncation"]["status"] == "FAIL" and new["output_integrity"]["status"] == "PASS"
          and "own summary vs rescored" in proc.stdout and "output_integrity" in proc.stdout)
    check(ok, f"--rescore reclassifies old-format cut calls ({cut}) and prints old vs new verdicts: budget_truncation "
              f"{new['budget_truncation']['status']}, output_integrity FAIL -> {new['output_integrity']['status']}")
    rows.append({"guard": "--rescore of an S3-format file", "expected": "cut calls reclassified, old vs new printed",
                 "got": f"budget_truncation {new['budget_truncation']['status']}, output_integrity {new['output_integrity']['status']}", "ok": ok})
    # --rescore honours --t-* overrides like a live run, and prints the thresholds it used.
    src = os.path.join(scratch, "fault-truncated_call")
    proc = subprocess.run([sys.executable, HARNESS, "--rescore", os.path.join(src, "events.jsonl"), "--out", os.path.join(scratch, "guard-rescore-override"),
                           "--t-budget-truncation-fraction", "0.5"], capture_output=True, text=True, timeout=120)
    new = statuses(json.loads(ls.read_text(os.path.join(scratch, "guard-rescore-override", "summary-rescored.json"))))
    ok = new["budget_truncation"]["status"] == "PASS" and "overridden on the command line: budget_truncation_fraction" in proc.stdout
    check(ok, f"--rescore applies --t-budget-truncation-fraction 0.5 (budget_truncation {new['budget_truncation']['status']}) and prints the thresholds")
    rows.append({"guard": "--rescore --t-budget-truncation-fraction 0.5", "expected": "override applied and printed",
                 "got": f"budget_truncation {new['budget_truncation']['status']}", "ok": ok})
    # Impossible configurations are refused before anything runs.
    for args, what in [(["--context-limit", "6000"], "a context too small for the budgets"),
                       (["--min-task-reply", "4000"], "--min-task-reply above --max-tokens"),
                       (["--spiral-turns", "0"], "--spiral-turns 0")]:
        out = os.path.join(scratch, "guard-config-" + args[0].strip("-"))
        server, _, url = mock_server.start(context_limit=CONTEXT)
        try:
            code, log = run_harness(url, out, args)
        finally:
            server.shutdown()
        ok = code == 2 and "refused" in log and not os.path.exists(os.path.join(out, "state.json"))
        check(ok, f"refused: {what} (exit {code})")
        rows.append({"guard": f"config: {what}", "expected": "exit 2, nothing run", "got": f"exit {code}", "ok": ok})
    # A server that sends no usage frame: the wire check aborts with exit 2.
    out = os.path.join(scratch, "guard-no-usage")
    server, _, url = mock_server.start(faults=["no_usage"], context_limit=CONTEXT)
    try:
        code, log = run_harness(url, out)
    finally:
        server.shutdown()
    ok = code == 2 and "has no usage" in log
    check(ok, f"a reply without usage aborts the run (exit {code})")
    rows.append({"guard": "no usage frame (no_usage)", "expected": "exit 2, wire check", "got": f"exit {code}", "ok": ok})
    # A --context-limit above what the server reserves is refused before anything runs.
    out = os.path.join(scratch, "guard-reserve")
    server, _, url = mock_server.start(context_limit=CONTEXT, reserve=CONTEXT // 2)
    try:
        code, log = run_harness(url, out)
    finally:
        server.shutdown()
    ok = code == 2 and "exceeds the server's reserved context" in log and not os.path.exists(os.path.join(out, "state.json"))
    check(ok, f"a context limit above the server's reservation is refused (exit {code})")
    rows.append({"guard": f"--context-limit {CONTEXT} vs server reserve {CONTEXT // 2}", "expected": "exit 2, nothing run", "got": f"exit {code}", "ok": ok})
    # The runbook's dry run: two tasks, no control arm, a forced compaction, inside the reservation.
    out = os.path.join(scratch, "guard-dry-run")
    server, _, url = mock_server.start(context_limit=CONTEXT)
    try:
        code, log = run_harness(url, out, ["--tasks", "t01_slugify,t02_stock_bug", "--no-control", "--compact-every", "6", "--max-turns", "30", "--t-min-compactions", "1"])
    finally:
        server.shutdown()
    s = load_summary(out)
    v = statuses(s)
    ok = (s["totals"]["compactions"] >= 1 and v["http_errors"]["status"] == "PASS" and s["totals"]["over_reservation"] == 0
          and v["quality_vs_control"]["status"] == "NO DATA" and v["recall"]["status"] == "PASS"
          and v["vram_flat"]["status"] == "NO DATA" and v["rss_growth"]["status"] == "NO DATA"
          and any("too short to judge memory" in n for n in s["notes"]) and s["overall"] == "INCOMPLETE")
    # With one compaction accepted (--t-min-compactions 1), nothing fails: the run is INCOMPLETE, not FAIL.
    check(ok, f"the dry run's memory verdicts read NO DATA and the report says it is too short to judge memory "
              f"(overall {s['overall']}: {[x for x, y in v.items() if y['status'] == 'FAIL']} failed)")
    check(ok, f"the dry run compacts ({s['totals']['compactions']}), stays inside the reservation, and reads NO DATA without a control arm")
    rows.append({"guard": "dry run: --no-control --compact-every 6 --max-turns 30", "expected": "1+ compaction, no error, quality NO DATA",
                 "got": f"{s['totals']['compactions']} compactions, http_errors {v['http_errors']['status']}, quality {v['quality_vs_control']['status']}", "ok": ok})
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
    guard_rows = [] if args.skip_faults else check_guards(out)
    result = {"passed": not FAILURES, "failures": FAILURES, "tasks": task_rows, "clean_verdicts": summary["verdicts"],
              "clean_totals": summary["totals"], "faults": fault_rows, "guards": guard_rows, "seconds": round(time.time() - started, 1),
              "python": sys.version.split()[0], "platform": sys.platform}
    ls.write_text(os.path.join(out, "selftest.json"), json.dumps(result, indent=2))
    md = [f"# Soak harness self-test: {'PASS' if not FAILURES else 'FAIL'}", "",
          f"Python {result['python']} on {result['platform']}, {result['seconds']} s.", "",
          "## Clean run (interrupted by STOP, finished with --resume)", "", "| Verdict | Status | Value |", "|---|---|---|"]
    md += [f"| {v['name']} | {v['status']} | {v['value']} |" for v in summary["verdicts"]]
    if fault_rows:
        md += ["", "## Fault injection", "", "| Fault | Target verdict | Status | Value | Other verdicts not passing |", "|---|---|---|---|---|"]
        md += [f"| {r['fault']} | {r['verdict']} | {r['status']} (exit {r['exit']}) | {r['value']} | {', '.join(r['also_not_pass']) or '-'} |" for r in fault_rows]
    if guard_rows:
        md += ["", "## Guards", "", "| Case | Expected | Got | OK |", "|---|---|---|---|"]
        md += [f"| {r['guard']} | {r['expected']} | {r['got']} | {r['ok']} |" for r in guard_rows]
    if FAILURES:
        md += ["", "## Failures", ""] + [f"- {f}" for f in FAILURES]
    ls.write_text(os.path.join(out, "selftest.md"), "\n".join(md) + "\n")
    print(f"\nself-test {'PASS' if not FAILURES else 'FAIL'} in {result['seconds']} s; results in {out}", flush=True)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
