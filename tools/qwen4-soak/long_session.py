#!/usr/bin/env python3
"""Long agentic coding-session soak against an OpenAI-compatible /v1/chat/completions server (the HartsyInference API).

One growing conversation works through a graded suite of small Python coding tasks with tools (list_dir, read_file,
write_file, edit_file, run_tests, run_python) that this script executes itself in a per-run workspace. The whole
conversation is sent each turn, as a coding harness does. Near the reserved context it compacts (the model writes a
state summary, a fresh conversation starts from it) and goes on, round after round, until --max-hours or --max-turns.
A control arm runs the last four tasks first, each in a fresh conversation. Every request is checkpointed to
<out>/events.jsonl and <out>/state.json, so an interrupted run resumes with --resume. At the end the verdicts are
printed and written to <out>/summary.json and <out>/report.md.

    python3 long_session.py --base-url http://127.0.0.1:5077 --model /path/model.gguf --out /path/run \
        [--context-limit 32768] [--max-hours 3] [--server-pid PID]
    python3 long_session.py --out /path/run --resume          # continue an interrupted run
    python3 long_session.py --out /path/run --report-only     # recompute the verdicts from the records

Stop safely with `touch <out>/STOP` (it stops before the next request) or Ctrl+C / SIGTERM; both keep the checkpoint.
Stdlib only. The README beside this file has the thresholds and the box runbook.
"""
import argparse
import http.client
import json
import math
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS_DIR = os.path.join(HERE, "tasks")
STATE_VERSION = 1

# Verdict thresholds. Each default and its reason is in README.md ("Verdicts"); they were fixed before any result.
DEFAULT_THRESHOLDS = {
    "quality_tolerance_tasks": 1,      # late-session pass count (out of the 4 control tasks) may trail the control by at most 1
    "decode_ratio": 0.85,              # median decode tok/s of the last quarter >= 85% of the first quarter
    "min_decode_tokens": 16,           # requests with fewer completion tokens are too short to time decode
    "cache_ratio": 0.90,               # cached_tokens / prompt_tokens on a follow-up turn
    "cache_allow_fraction": 0.05,      # share of follow-up turns allowed below cache_ratio
    "ttft_ms": 3000.0,                 # timings.prompt_ms on cache-hit turns ...
    "ttft_percentile": 95,             # ... at this percentile
    "tool_json_fraction": 0.01,        # malformed tool-call arguments allowed: 1% of calls, at least 1
    "vram_pct": 3.0,                   # every card within +-3% of its reading after the first turn
    "rss_growth_mib": 1024.0,          # server VmRSS growth over the session
    "min_compactions": 2,              # the soak must cross at least this many compactions
    "warmup_tasks": 3,                 # (legacy, reported only) the old warm-up: this many main-arm tasks
    "warmup_requests": 0,              # (legacy, reported only) or this many requests
    # Memory over the session, from the S3 box run: RssAnon climbs for ~45 min then oscillates (a plateau), and a card's
    # allocator high-water mark steps up (+64 MiB at a time) and stays. The session is cut in thirds by time; the first
    # third is warm-up, and the high-water mark (maximum) of the last third is compared with that of the middle third.
    # A plateau, an oscillation whose period is under a third of the run, and allocator steps under the limit pass; a
    # steady leak fails. The limits assume a run of about 3 hours (thirds an hour apart): see the README.
    # A leak on an oscillation raises the last third's peak by rate x the time between the two thirds' last peaks, which
    # for periods up to a third (60 min) is at least 30 min: a 300 MiB/h leak adds >= 150 MiB, a plateau ~0.
    "rss_highwater_growth_mib": 100.0,
    "vram_highwater_growth_mib": 80.0,   # S3 steps add +64 MiB per third; a 100 MiB/h leak adds ~100 MiB
    "vram_highwater_growth_pct": 3.0,    # and at most 3% of the card's middle-third high-water mark
    "memory_min_hours": 1.5,             # a shorter run (by its samples) is too short to judge memory: NO DATA
    "memory_min_samples_per_third": 30,
    # Task turns that ran out of max_tokens with no tool call (likely a long write_file call cut off): above this share
    # of task turns, budget_truncation fails (a real agent client would see the same empty replies).
    "budget_truncation_fraction": 0.01,
}

SYSTEM_PROMPT = """You are an autonomous coding agent working in a sandboxed workspace on small Python projects.

You can call tools to list directories, read files, write files, edit files with exact string replacement, run a project's unit tests and run short Python snippets. All paths are relative to the workspace root; each task names its project folder.

How to work:
- Inspect the relevant files before changing them.
- Make the smallest change that fully solves the task. Keep existing behaviour that the task does not ask you to change.
- Run the project's tests with run_tests and fix any failure before you finish.
- When the task is complete, reply with a short summary of what you changed and do not call any more tools.
- Nobody can answer questions during a task. If something is ambiguous, make a reasonable decision and document it the way the task asks.
- The standard library is all you have; there is no network access."""

COMPACT_PROMPT = ("The conversation is getting long and is about to be compacted. Write a concise state summary of the work so "
                  "far for your own future reference: for each task, its project folder, ticket ID, what you changed and whether "
                  "its tests passed; any decisions you made; and what is still in progress. Do not call any tools. Keep it under "
                  "300 words.")
NEEDLE_PROMPT = ("Quick check (no tools needed): what sprint codename was given at the start of this conversation? "
                 "Reply with only the codename.")
NO_TOOLS_RESULT = "Tools are not available for this question. Answer from memory, without tools."
NUDGE_PROMPT = "Your last reply was cut off at the token limit. Continue where you stopped."
TRUNCATED_CALL_PROMPT = ("Your last reply ran out of tokens while writing a tool call, so the call was lost. Send it again; "
                         "for a large file, use edit_file for the part that changes or write it in smaller pieces.")
DROPPED_CALL_PROMPT = ("Your last reply looks like a tool call, but no call was received (it could not be parsed). "
                       "Send the call again as a proper tool call.")

TOOLS = [
    {"type": "function", "function": {
        "name": "list_dir", "description": "List the files and folders in a directory of the workspace (folders end with /).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Directory, relative to the workspace root. Default '.'"}}}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file. Long files are returned in slices: use start_line and max_lines.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path relative to the workspace root."},
            "start_line": {"type": "integer", "description": "First line to return, 1-based. Default 1."},
            "max_lines": {"type": "integer", "description": "Most lines to return. Default 400."}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a text file with the given content. Parent folders are created.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string", "description": "The complete new file content."}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit_file", "description": "Replace one exact occurrence of old_text with new_text in a file. old_text must occur exactly once.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
            "required": ["path", "old_text", "new_text"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the unittest suite of a project folder (python -m unittest discover -s tests) and return its output.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "The project folder."}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_python", "description": "Run a short Python snippet and return its stdout and stderr. Use print() to see values.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string"},
            "cwd": {"type": "string", "description": "Working directory relative to the workspace root (a project folder makes its packages importable). Default '.'"}},
            "required": ["code"]}}},
]

CODENAME_WORDS = (["amber", "cobalt", "crimson", "silver", "jade", "ochre", "violet", "teal", "scarlet", "ivory", "indigo", "umber"],
                  ["heron", "falcon", "otter", "lynx", "badger", "marten", "osprey", "ibis", "puffin", "gecko", "bison", "wren"])

MAX_TOOL_CHARS = 12000
PROBE_QUESTION_TOKENS = 200      # a probe or summary question, with its chat markup


class StopRun(Exception):
    """Stop now, keeping the checkpoint (STOP file, Ctrl+C or SIGTERM)."""


class ServerDied(Exception):
    """Too many requests in a row got no answer: the server is gone. The run stops with its checkpoint (exit 4)."""


class WireError(Exception):
    """The server's replies lack a field the verdicts need; a run would only collect NO DATA."""


# ----------------------------------------------------------------------------------------------------------------------
# Files and the task suite
# ----------------------------------------------------------------------------------------------------------------------

def read_text(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.read().replace("\r\n", "\n")


def write_text(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def copy_tree(src, dst):
    """Copies a seed or solution tree, text normalized to LF so the box and a Windows checkout see the same bytes."""
    for folder, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel = os.path.relpath(folder, src)
        target = os.path.normpath(os.path.join(dst, rel))
        os.makedirs(target, exist_ok=True)
        for name in files:
            source = os.path.join(folder, name)
            try:
                write_text(os.path.join(target, name), read_text(source))
            except UnicodeDecodeError:
                shutil.copyfile(source, os.path.join(target, name))


def load_suite(tasks_dir=TASKS_DIR):
    """The coding tasks in order and the probe templates, from tasks/*/task.json."""
    coding, probes = [], {}
    for name in sorted(os.listdir(tasks_dir)):
        path = os.path.join(tasks_dir, name, "task.json")
        if not os.path.isfile(path):
            continue
        task = json.loads(read_text(path))
        task["dir"] = os.path.join(tasks_dir, name)
        if task.get("kind") == "probe":
            probes[task["probe"]] = task
        else:
            coding.append(task)
    return coding, probes


def apply_reference(task, project_dir, alt=False):
    """Applies a task's reference solution (solution/ or solution_alt/ files, then its solution_edits) to project_dir."""
    folder = os.path.join(task["dir"], "solution_alt" if alt else "solution")
    if os.path.isdir(folder):
        copy_tree(folder, project_dir)
    for edit in task.get("solution_edits", []):
        path = os.path.join(project_dir, edit["path"])
        text = read_text(path)
        if text.count(edit["old"]) != 1:
            raise ValueError(f"{task['id']}: reference edit does not match {edit['path']} exactly once")
        write_text(path, text.replace(edit["old"], edit["new"]))


def _clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # Best effort "no network": the stdlib cannot sandbox sockets, but every proxy-aware client goes nowhere.
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        env[key] = "http://127.0.0.1:9"
    env["no_proxy"] = env["NO_PROXY"] = ""
    return env


_NO_NET_PREFIX = None


def no_network_prefix():
    """["unshare", "-rn"] when this Linux host lets an unprivileged user open a network namespace (then the child has no
    network at all), else [] and only the proxy variables of _clean_env stand in. Probed once."""
    global _NO_NET_PREFIX
    if _NO_NET_PREFIX is None:
        _NO_NET_PREFIX = []
        if sys.platform.startswith("linux") and shutil.which("unshare"):
            try:
                if subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0:
                    _NO_NET_PREFIX = ["unshare", "-rn"]
            except (OSError, subprocess.SubprocessError):
                pass
    return _NO_NET_PREFIX


OUTPUT_KEEP = 64 * 1024          # bytes of a subprocess's output kept (head and tail)
OUTPUT_KILL = 1024 * 1024        # a subprocess that writes more than this is killed
LIMIT_AS = 4 * 1024 ** 3         # address space of model code (POSIX, via resource)
LIMIT_FSIZE = 256 * 1024 ** 2    # largest file model code may write


def _limits(cpu_seconds):
    """preexec_fn for model code on POSIX: caps memory, CPU time and file size so a runaway test cannot starve the server."""
    def apply():
        import resource
        for name, value in (("RLIMIT_AS", LIMIT_AS), ("RLIMIT_CPU", int(cpu_seconds) + 5), ("RLIMIT_FSIZE", LIMIT_FSIZE)):
            if hasattr(resource, name):
                try:
                    resource.setrlimit(getattr(resource, name), (value, value))
                except (ValueError, OSError):
                    pass
    return apply


def _kill_tree(proc):
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    else:
        proc.kill()


def run_process(cmd, cwd, timeout, home=None):
    """Runs model code without network, with resource limits (POSIX), a throwaway HOME, a wall timeout and a bounded output:
    the first and last 32 KiB are kept, and a process that writes more than 1 MiB is killed. Returns (returncode or None
    when killed, output text)."""
    cmd = no_network_prefix() + list(cmd)
    env = _clean_env()
    if home:
        os.makedirs(home, exist_ok=True)
        env["HOME"] = env["USERPROFILE"] = home
    kwargs = {"cwd": cwd, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "env": env, "stdin": subprocess.DEVNULL}
    if os.name == "posix":
        kwargs["start_new_session"] = True
        kwargs["preexec_fn"] = _limits(timeout)
    proc = subprocess.Popen(cmd, **kwargs)
    head, tail, total, why = bytearray(), bytearray(), [0], [None]

    def pump():
        while True:
            chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(65536)
            if not chunk:
                return
            total[0] += len(chunk)
            room = OUTPUT_KEEP // 2 - len(head)
            if room > 0:
                head.extend(chunk[:room])
                chunk = chunk[room:]
            tail.extend(chunk)
            del tail[:-OUTPUT_KEEP // 2]
            if total[0] > OUTPUT_KILL and why[0] is None:
                why[0] = f"killed: more than {OUTPUT_KILL // 1024} KiB of output"
                _kill_tree(proc)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        why[0] = why[0] or f"killed after {timeout} s"
        _kill_tree(proc)
        proc.wait()
    reader.join(timeout=10)
    text = head.decode("utf-8", errors="replace")
    if total[0] > len(head):
        dropped = total[0] - len(head) - len(tail)
        text += (f"\n... [{dropped} bytes of output dropped] ...\n" if dropped > 0 else "") + tail.decode("utf-8", errors="replace")
    if why[0]:
        return None, text + f"\n[{why[0]}]"
    return proc.returncode, text


def run_unittest(project_dir, pattern="test*.py", timeout=120, home=None):
    """Returns (returncode or None, output, tests ran)."""
    if not os.path.isdir(os.path.join(project_dir, "tests")):
        return 1, "no tests/ folder", 0
    cmd = [sys.executable, "-E", "-s", "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-p", pattern]
    code, out = run_process(cmd, project_dir, timeout, home or os.path.join(project_dir, "..", ".harness-home"))
    ran = re.findall(r"^Ran (\d+) tests? in", out, re.MULTILINE)
    return code, out, int(ran[-1]) if ran else 0


def grade(task, project_dir, scratch_root, timeout=120):
    """Grades a finished attempt on a copy of its project with the hidden tests (or by mutation). Returns a dict with 'passed'."""
    os.makedirs(scratch_root, exist_ok=True)
    work = tempfile.mkdtemp(prefix="grade-", dir=scratch_root)
    try:
        copy = os.path.join(work, "project")
        shutil.copytree(project_dir, copy, ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(os.path.join(copy, "tests"), exist_ok=True)
        init = os.path.join(copy, "tests", "__init__.py")
        if not os.path.exists(init):
            write_text(init, "")
        spec = task["grading"]
        if spec["kind"] == "unittest":
            hidden = os.path.join(task["dir"], "hidden")
            for name in os.listdir(hidden):
                if name.endswith(".py"):
                    write_text(os.path.join(copy, "tests", name), read_text(os.path.join(hidden, name)))
            code, out, ran = run_unittest(copy, "test_hidden*.py", timeout)
            return {"passed": code == 0 and ran > 0, "ran": ran, "returncode": code, "output_tail": out[-1500:]}
        if spec["kind"] == "mutation":
            target = os.path.join(copy, spec["target"])
            original = read_text(os.path.join(task["dir"], "seed", spec["target"]))
            write_text(target, original)   # graded against the original module even if the attempt edited it
            code, out, ran = run_unittest(copy, "test*.py", timeout)
            result = {"baseline_returncode": code, "ran": ran, "killed": 0, "mutants": len(spec["mutants"]),
                      "output_tail": out[-1500:]}
            if code != 0 or ran < spec.get("min_tests", 1):
                result["passed"] = False
                result["reason"] = "the written tests do not pass on the original code" if code != 0 else "too few tests"
                return result
            survived = []
            for index, mutant in enumerate(spec["mutants"]):
                if original.count(mutant["old"]) != 1:
                    raise ValueError(f"{task['id']}: mutant {index} does not match the target exactly once")
                write_text(target, original.replace(mutant["old"], mutant["new"]))
                mcode, _, _ = run_unittest(copy, "test*.py", timeout)
                if mcode == 0:
                    survived.append(index)
            write_text(target, original)
            result["killed"] = len(spec["mutants"]) - len(survived)
            result["survived"] = survived
            result["passed"] = result["killed"] >= spec["min_killed"]
            return result
        raise ValueError(f"unknown grading kind {spec['kind']!r}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def read_decision(project_dir):
    """The 'leftover: first|last' choice in DECISIONS.md, or None."""
    path = os.path.join(project_dir, "DECISIONS.md")
    if not os.path.isfile(path):
        return None
    found = {m.lower() for m in re.findall(r"^\s*leftover:\s*(first|last)\s*$", read_text(path), re.IGNORECASE | re.MULTILINE)}
    return found.pop() if len(found) == 1 else None


# ----------------------------------------------------------------------------------------------------------------------
# Workspace tools
# ----------------------------------------------------------------------------------------------------------------------

class ToolError(Exception):
    pass


class Workspace:
    def __init__(self, root, test_timeout=120, python_timeout=30):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self.test_timeout = test_timeout
        self.python_timeout = python_timeout
        self._snippets = 0

    def resolve(self, rel):
        if not isinstance(rel, str):
            raise ToolError("path must be a string")
        full = os.path.abspath(os.path.join(self.root, rel))
        if os.path.commonpath([full, self.root]) != self.root:
            raise ToolError(f"path {rel!r} is outside the workspace")
        return full

    def list_dir(self, path="."):
        full = self.resolve(path or ".")
        if not os.path.isdir(full):
            raise ToolError(f"{path} is not a directory")
        names = []
        for name in sorted(os.listdir(full)):
            if name in ("__pycache__", ".harness"):
                continue
            names.append(name + "/" if os.path.isdir(os.path.join(full, name)) else name)
        return "\n".join(names) if names else "(empty)"

    def read_file(self, path, start_line=1, max_lines=400):
        full = self.resolve(path)
        if not os.path.isfile(full):
            raise ToolError(f"{path} does not exist")
        lines = read_text(full).split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        start = max(int(start_line or 1), 1)
        count = max(1, min(int(max_lines or 400), 400))
        chunk = lines[start - 1:start - 1 + count]
        end = start - 1 + len(chunk)
        header = f"{path}: lines {start}-{end} of {len(lines)}" if len(lines) else f"{path}: empty file"
        return header + "\n" + "\n".join(chunk)

    def write_file(self, path, content):
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        full = self.resolve(path)
        write_text(full, content)
        return f"wrote {path} ({len(content.splitlines())} lines)"

    def edit_file(self, path, old_text, new_text):
        full = self.resolve(path)
        if not os.path.isfile(full):
            raise ToolError(f"{path} does not exist")
        if not isinstance(old_text, str) or not isinstance(new_text, str) or not old_text:
            raise ToolError("old_text and new_text must be strings and old_text non-empty")
        text = read_text(full)
        count = text.count(old_text)
        if count != 1:
            raise ToolError(f"old_text occurs {count} times in {path}; it must occur exactly once")
        write_text(full, text.replace(old_text, new_text))
        return f"edited {path}"

    def run_tests(self, path):
        full = self.resolve(path)
        if not os.path.isdir(full):
            raise ToolError(f"{path} is not a directory")
        code, out, ran = run_unittest(full, "test*.py", self.test_timeout, os.path.join(self.root, ".harness", "home"))
        status = "stopped" if code is None else f"exit code {code}"
        return f"{status}, {ran} tests ran\n{out}"

    def run_python(self, code, cwd="."):
        if not isinstance(code, str):
            raise ToolError("code must be a string")
        folder = self.resolve(cwd or ".")
        if not os.path.isdir(folder):
            raise ToolError(f"{cwd} is not a directory")
        self._snippets += 1
        script = os.path.join(self.root, ".harness", f"snippet_{os.getpid()}_{self._snippets}.py")
        write_text(script, code)
        rc, out = run_process([sys.executable, "-E", "-s", script], folder, self.python_timeout, os.path.join(self.root, ".harness", "home"))
        os.remove(script)
        status = "stopped" if rc is None else f"exit code {rc}"
        return f"{status}\n{out}"

    def execute(self, name, args):
        """Runs one tool call; returns (result text, ok)."""
        handlers = {"list_dir": self.list_dir, "read_file": self.read_file, "write_file": self.write_file,
                    "edit_file": self.edit_file, "run_tests": self.run_tests, "run_python": self.run_python}
        if name not in handlers:
            return f"Error: unknown tool {name!r}. Available: {', '.join(handlers)}", False
        try:
            text = handlers[name](**args)
            ok = True
        except TypeError as error:
            text, ok = f"Error: bad arguments for {name}: {error}", False
        except (ToolError, OSError, ValueError) as error:
            text, ok = f"Error: {error}", False
        if len(text) > MAX_TOOL_CHARS:
            text = text[:MAX_TOOL_CHARS // 2] + f"\n... [{len(text) - MAX_TOOL_CHARS} characters cut] ...\n" + text[-MAX_TOOL_CHARS // 2:]
        return text, ok


# ----------------------------------------------------------------------------------------------------------------------
# Streaming client (frames as src/HartsyInference.API/Endpoints/ChatStreamTranslator.cs writes them)
# ----------------------------------------------------------------------------------------------------------------------

def stream_chat(base_url, body, stall_timeout, request_timeout):
    """POSTs a streamed chat completion and assembles it. Never raises; failures come back in 'error' / 'timeout'."""
    res = {"status": None, "error": None, "refused": False, "timeout": False, "content": "", "reasoning": "", "tool_calls": [],
           "finish_reason": None, "usage": None, "timings": None, "wall_s": 0.0, "wall_ttft_ms": None, "first_token_s": None,
           "last_token_s": None, "decode_errors": 0, "done": False, "frames": 0, "status_frames": 0}
    url = urllib.parse.urlsplit(base_url)
    started = time.monotonic()
    calls = {}
    conn = None
    try:
        conn_cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(url.hostname, url.port or (443 if url.scheme == "https" else 80), timeout=stall_timeout)
        path = url.path.rstrip("/") + "/v1/chat/completions"
        conn.request("POST", path, body=json.dumps(body).encode("utf-8"),
                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        res["status"] = resp.status
        if resp.status != 200:
            text = resp.read().decode("utf-8", errors="replace")
            res["error"] = f"HTTP {resp.status}: {text[:600]}"
            res["refused"] = True
            return res
        event, data_lines = None, []
        while True:
            if time.monotonic() - started > request_timeout:
                res["timeout"] = True
                res["error"] = f"request exceeded {request_timeout} s"
                return res
            raw = resp.readline()
            if not raw:
                break
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                res["decode_errors"] += 1
                line = raw.decode("utf-8", errors="replace")
            line = line.rstrip("\r\n")
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event = line[6:].strip()
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
                continue
            if line != "" or not data_lines:
                continue
            data = "\n".join(data_lines)
            name, event, data_lines = event, None, []
            if name == "error":
                # SseHelpers.ErrorEvent: a failure after the headers, as a named frame; the stream then ends without [DONE].
                try:
                    message = json.loads(data).get("message", data)
                except (ValueError, AttributeError):
                    message = data
                res["error"] = f"stream error event: {message}"
                return res
            if name not in (None, "message"):
                res["status_frames"] += 1   # hartsy.status: queue and prefill progress, not a chunk
                continue
            if data == "[DONE]":
                res["done"] = True
                break
            frame = json.loads(data)
            res["frames"] += 1
            if "error" in frame:
                err = frame["error"]
                res["error"] = "stream error: " + (err.get("message", str(err)) if isinstance(err, dict) else str(err))
                return res
            if frame.get("usage"):
                res["usage"] = frame["usage"]
            if frame.get("timings"):
                res["timings"] = frame["timings"]
            for choice in frame.get("choices") or []:
                delta = choice.get("delta") or {}
                now = time.monotonic() - started
                produced = False
                if delta.get("content"):
                    res["content"] += delta["content"]
                    produced = True
                if delta.get("reasoning_content"):
                    res["reasoning"] += delta["reasoning_content"]
                    produced = True
                for part in delta.get("tool_calls") or []:
                    index = part.get("index", len(calls))
                    call = calls.setdefault(index, {"id": None, "name": "", "arguments": ""})
                    if part.get("id"):
                        call["id"] = part["id"]
                    fn = part.get("function") or {}
                    if fn.get("name"):
                        call["name"] = fn["name"]
                    if fn.get("arguments"):
                        call["arguments"] += fn["arguments"]
                    produced = True
                if produced:
                    if res["first_token_s"] is None:
                        res["first_token_s"] = now
                        res["wall_ttft_ms"] = now * 1000.0
                    res["last_token_s"] = now
                if choice.get("finish_reason"):
                    res["finish_reason"] = choice["finish_reason"]
        if not res["done"]:
            res["error"] = "the stream ended without [DONE]"
    except (TimeoutError, OSError) as error:
        if "timed out" in str(error).lower() or isinstance(error, TimeoutError):
            res["timeout"] = True
            res["error"] = f"no data for {stall_timeout} s"
        else:
            res["error"] = f"{type(error).__name__}: {error}"
    except (http.client.HTTPException, ValueError) as error:
        res["error"] = f"{type(error).__name__}: {error}"
    finally:
        res["wall_s"] = time.monotonic() - started
        res["tool_calls"] = [dict(calls[i], index=i) for i in sorted(calls)]
        if conn is not None:
            conn.close()
    return res


# ----------------------------------------------------------------------------------------------------------------------
# Output integrity
# ----------------------------------------------------------------------------------------------------------------------

def _repeat_loop(text):
    """True when the text ends in a block repeated 4+ times, or one 8-word sequence covers 30%+ of a long text."""
    tail = text.rstrip()[-2000:]
    for period in range(4, 201):
        if len(tail) < period * 4:
            break
        block = tail[-period:]
        # Three distinct characters at least, so a rule of "====" or "----" is not a loop.
        if len(set(block.strip())) >= 3 and tail.endswith(block * 4):
            return True
    words = text.split()
    if len(words) >= 80:
        counts = {}
        for i in range(len(words) - 7):
            gram = tuple(words[i:i + 8])
            counts[gram] = counts.get(gram, 0) + 1
        top = max(counts.values())
        if top >= 8 and top * 8 >= 0.3 * len(words):
            return True
    return False


def _token_run(text):
    """One non-space character 200+ times in a row, or one word 40+ times in a row."""
    if re.search(r"(\S)\1{199,}", text):
        return True
    run, previous = 0, None
    for word in re.findall(r"\w+", text.lower()):
        run = run + 1 if word == previous else 1
        previous = word
        if run >= 40:
            return True
    return False


_OPEN_CALL = re.compile(r"<\s*tool_call\b|<\s*function\s*=")
_CLOSE_CALL = re.compile(r"<\s*/\s*tool_call\s*>|<\s*/\s*function\s*>")


def unclosed_call_markup(content):
    """Call markup that opens and never closes: what the engine returns as content when max_tokens cuts a tool call."""
    content = content or ""
    return len(_OPEN_CALL.findall(content)) > len(_CLOSE_CALL.findall(content))


def tool_call_truncated(purpose, finish_reason, completion_tokens, max_tokens, n_tool_calls, content_chars, unclosed=False):
    """A task turn that ran out of max_tokens without a tool call: with empty or reasoning-only content (the engine drops an
    unclosed call), or with an unclosed call header in its content (the engine returns the partial call as text). The
    likely cause is a long write_file cut off; a reply with real content or a closed tool call is judged as before."""
    if purpose != "task" or finish_reason != "length" or n_tool_calls:
        return False
    if unclosed:
        return True
    return bool(max_tokens) and (completion_tokens or 0) >= max_tokens - 1 and not content_chars


def integrity_flags(content, reasoning, finish_reason, tool_calls, decode_errors=0):
    """Heuristic flags for one reply; an empty list is a clean reply."""
    flags = []
    both = content + "\n" + reasoning
    if decode_errors or "�" in both:
        flags.append("garbled")
    if sum(1 for ch in both if ord(ch) < 32 and ch not in "\n\r\t"):
        flags.append("control_chars")
    if not content.strip() and not tool_calls:
        flags.append("thinking_unclosed" if reasoning.strip() and finish_reason == "length" else "empty_reply")
    if "<think>" in content or "</think>" in content:
        flags.append("think_tag_in_content")
    if _repeat_loop(content) or _repeat_loop(reasoning):
        flags.append("repetition_loop")
    if _token_run(content) or _token_run(reasoning):
        flags.append("token_run")
    return flags


_CALL_MARKUP = re.compile(r"<\s*/?\s*(?:tool_call\b|function\s*=|parameter\s*=)|\{\s*\"name\"\s*:\s*\"(?:%s)\"" %
                          "|".join(t["function"]["name"] for t in TOOLS))


def suspected_dropped_call(content, tool_calls, finish_reason):
    """A tool call the engine's parser dropped: Qwen4 calls arrive whole, and a body the parser refuses is discarded (logged
    at Debug), so nothing malformed reaches the wire. What is visible is a reply without a call that shows call markup in its
    content, or a tool_calls finish that carries no call."""
    if tool_calls:
        return False
    return finish_reason == "tool_calls" or bool(_CALL_MARKUP.search(content or ""))


# ----------------------------------------------------------------------------------------------------------------------
# System sampler
# ----------------------------------------------------------------------------------------------------------------------

def parse_nvidia_smi(text):
    """Rows of `nvidia-smi --query-gpu=index,memory.used,utilization.gpu,memory.total --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                gpus.append({"index": int(parts[0]), "mem_used_mib": float(parts[1]), "util_pct": float(parts[2]),
                             "mem_total_mib": float(parts[3]) if len(parts) > 3 else None})
            except ValueError:
                continue
    return gpus


def parse_proc_status(text):
    """VmRSS, RssAnon and VmHWM in MiB from the text of /proc/<pid>/status."""
    out = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key in ("VmRSS", "RssAnon", "VmHWM") and value.split():
            out[key] = int(value.split()[0]) / 1024.0
    return out


def parse_free(text):
    """(used, available) MiB from `free -m`."""
    for line in text.splitlines():
        if line.startswith("Mem:"):
            cols = line.split()
            return float(cols[2]), (float(cols[6]) if len(cols) > 6 else None)
    return None, None


def sample_system(server_pid=None):
    """One reading: GPUs (nvidia-smi), the server's VmRSS/RssAnon (/proc), host memory (free -m). Missing parts are None."""
    record = {"gpus": None, "rss_mib": None, "rss_anon_mib": None, "host_used_mib": None, "host_avail_mib": None}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        record["gpus"] = parse_nvidia_smi(out) or None
    except (OSError, subprocess.SubprocessError):
        pass
    if server_pid:
        try:
            with open(f"/proc/{server_pid}/status", encoding="ascii", errors="replace") as handle:
                status = parse_proc_status(handle.read())
            record["rss_mib"] = status.get("VmRSS")
            record["rss_anon_mib"] = status.get("RssAnon")
        except OSError:
            pass
    try:
        record["host_used_mib"], record["host_avail_mib"] = parse_free(
            subprocess.run(["free", "-m"], capture_output=True, text=True, timeout=10).stdout)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return record


class Sampler(threading.Thread):
    """Appends a reading to samples.jsonl every interval seconds, tagged with the latest request sequence number."""

    def __init__(self, path, interval, server_pid, mock_url, get_seq):
        super().__init__(daemon=True)
        self.path, self.interval, self.server_pid, self.mock_url, self.get_seq = path, interval, server_pid, mock_url, get_seq
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

    def sample_now(self):
        """Takes and appends one reading; returns it."""
        if self.mock_url:
            try:
                with urllib.request.urlopen(self.mock_url.rstrip("/") + "/mock/system", timeout=10) as resp:
                    record = json.loads(resp.read().decode("utf-8"))
            except (OSError, ValueError):
                record = {}
        else:
            record = sample_system(self.server_pid)
        record.update({"t": time.time(), "seq": self.get_seq()})
        with self.lock:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        return record

    def run(self):
        while not self.stop_event.wait(self.interval):
            self.sample_now()


# ----------------------------------------------------------------------------------------------------------------------
# The session
# ----------------------------------------------------------------------------------------------------------------------

def est_tokens(obj, chars_per_token):
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return int(math.ceil(len(text) / chars_per_token))


def codename(seed, conv_index):
    rng = random.Random(seed * 1000003 + conv_index)
    return f"{rng.choice(CODENAME_WORDS[0])}-{rng.choice(CODENAME_WORDS[1])}-{rng.randint(1000, 9999)}"


class Session:
    def __init__(self, cfg, suite):
        self.cfg = cfg
        self.coding, self.probes = suite
        self.by_id = {t["id"]: t for t in self.coding}
        self.out = cfg["out"]
        self.events_path = os.path.join(self.out, "events.jsonl")
        self.state_path = os.path.join(self.out, "state.json")
        self.workspace = Workspace(os.path.join(self.out, "workspace"), cfg["test_timeout"], cfg["python_timeout"])
        self.grade_root = os.path.join(self.out, "tmp")
        self.t_start = time.monotonic()
        self.state = None
        self.seq = 0
        self.sampler = None

    # --- checkpoint ---------------------------------------------------------------------------------------------------

    def init_state(self):
        self.state = {"version": STATE_VERSION, "seq": 0, "elapsed_s": 0.0, "phase": "control" if self.cfg["control_tasks"] else "main",
                      "control_pos": 0, "round": 1, "task_pos": 0, "conv": None, "conv_counter": 0, "current": None,
                      "pending_probes": [], "first_sample_done": False, "finished": False, "stop_reason": None}
        self.elapsed_base = 0.0
        self.record({"kind": "session_start", "config": {k: v for k, v in self.cfg.items() if k != "out"},
                     "thresholds": self.cfg["thresholds"], "python": sys.version.split()[0]})
        self.save()

    def load_state(self):
        self.state = json.loads(read_text(self.state_path))
        self.seq = self.state["seq"]
        self.elapsed_base = self.state["elapsed_s"]
        # Records written after the last checkpoint are redone by the resumed run: drop them so nothing is counted twice.
        kept = []
        if os.path.exists(self.events_path):
            for line in read_text(self.events_path).splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("seq", 0) <= self.seq:
                    kept.append(line)
        write_text(self.events_path, "".join(k + "\n" for k in kept))
        self.record({"kind": "resume", "at_seq": self.seq})
        self.save()

    def elapsed(self):
        return self.elapsed_base + (time.monotonic() - self.t_start)

    def save(self):
        self.state["seq"] = self.seq
        self.state["elapsed_s"] = self.elapsed()
        tmp = self.state_path + ".tmp"
        write_text(tmp, json.dumps(self.state))
        os.replace(tmp, self.state_path)

    def record(self, rec):
        self.seq += 1
        rec = dict(rec, seq=self.seq, t=time.time(), elapsed_s=round(self.elapsed(), 2))
        with open(self.events_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return rec

    def progress(self, text):
        print(f"[{self.elapsed() / 60:6.1f} min, {self.state.get('requests', 0)} requests] {text}", flush=True)

    # --- limits -------------------------------------------------------------------------------------------------------

    def check_stop(self):
        if os.path.exists(os.path.join(self.out, "STOP")):
            raise StopRun("STOP file")

    def budget_exhausted(self):
        cfg = self.cfg
        if cfg["max_hours"] and self.elapsed() >= cfg["max_hours"] * 3600:
            return "max_hours"
        requests = self.state.get("requests", 0)
        if cfg["max_turns"] and requests >= cfg["max_turns"]:
            return "max_turns"
        return None

    def compaction_reserve(self):
        """Room the end of a conversation needs: the needle and the summary request with their full budgets, and up to two
        more probes (ticket, decision) with at least min(1024, probe budget) each; fit_reply gives them what is left, and a
        probe whose thinking a smaller budget cuts short is flagged probe_truncated, not scored as wrong."""
        return compaction_reserve_for(self.cfg)

    def soft_limit(self):
        """Compact before a request whose projected prompt passes this: the turn that crosses it still has --min-task-reply
        for its reply (earlier turns get up to --max-tokens), and after it the probes and the summary fit the reservation."""
        ctx = self.cfg["context_limit"]
        return min(self.cfg["compact_at"] * ctx, ctx - self.cfg.get("min_task_reply", self.cfg["max_tokens"]) - self.compaction_reserve())

    def must_compact(self, extra_text=""):
        conv = self.state["conv"]
        if conv["turns"] < 1:
            return False
        forced = self.cfg.get("compact_every") and conv["arm"] == "main" and conv["turns"] >= self.cfg["compact_every"]
        return bool(forced) or self.projected(extra_text) > self.soft_limit()

    # --- conversations ------------------------------------------------------------------------------------------------

    def new_conv(self, arm, prefix=""):
        self.state["conv_counter"] += 1
        index = self.state["conv_counter"]
        self.state["conv"] = {"index": index, "arm": arm, "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
                              "turns": 0, "last_prompt": None, "last_completion": 0, "msgs_at_last": 0,
                              "codename": codename(self.cfg["seed"], index), "first_user_pending": True, "prefix": prefix,
                              "tasks_done": [], "r01_done": False, "r02_done": False, "after_compaction": bool(prefix)}
        return self.state["conv"]

    def append_user(self, text):
        conv = self.state["conv"]
        if conv["first_user_pending"]:
            text = f"{conv['prefix']}Sprint codename: {conv['codename']}\n\n{text}"
            conv["first_user_pending"] = False
        conv["messages"].append({"role": "user", "content": text})

    def projected(self, extra_text=""):
        conv, cpt = self.state["conv"], self.cfg["chars_per_token"]
        extra = est_tokens(extra_text, cpt) if extra_text else 0
        if conv["last_prompt"] is None:
            return est_tokens(TOOLS, cpt) + est_tokens(conv["messages"], cpt) + extra
        return conv["last_prompt"] + conv["last_completion"] + est_tokens(conv["messages"][conv["msgs_at_last"]:], cpt) + extra

    def assistant_message(self, res):
        msg = {"role": "assistant", "content": res["content"] if (res["content"] or not res["tool_calls"]) else None}
        if res["reasoning"] and not self.cfg["drop_reasoning"]:
            msg["reasoning_content"] = res["reasoning"]   # Qwen4 keeps earlier reasoning in the prompt; echoing it keeps the prefix cached
        if res["tool_calls"]:
            msg["tool_calls"] = []
            for c in res["tool_calls"]:
                args = c["arguments"]
                try:
                    valid = isinstance(json.loads(args or "{}"), dict)
                except ValueError:
                    valid = False
                # The Qwen4 encoder refuses a history whose tool-call arguments are not a JSON object, so a malformed call is
                # sent back as "{}" (its tool result says it was malformed); echoing it verbatim would wedge the conversation.
                msg["tool_calls"].append({"id": c["id"] or f"call_{self.seq}_{c['index']}", "type": "function",
                                          "function": {"name": c["name"], "arguments": args if valid else "{}"},
                                          **({} if valid else {"_malformed": args[:2000]})})
        return msg

    @staticmethod
    def strip_private(msg):
        """Removes the harness-only _malformed markers before the message joins the conversation; returns the bad ids."""
        bad = {}
        for call in msg.get("tool_calls", []):
            if "_malformed" in call:
                bad[call["id"]] = call.pop("_malformed")
        return bad

    # --- one request --------------------------------------------------------------------------------------------------

    def request(self, purpose, attempt=None):
        """Sends the conversation; records every try. Returns the last result (check res['error'])."""
        conv, cfg = self.state["conv"], self.cfg
        side = purpose in ("probe", "needle", "compaction")
        if purpose == "task":
            # A task turn gets up to --max-tokens, but never eats into the room the end of the conversation needs; the
            # trigger keeps at least --min-task-reply available.
            room = cfg["context_limit"] - self.projected() - self.compaction_reserve() - 64
            want = max(cfg.get("min_task_reply", cfg["max_tokens"]), min(cfg["max_tokens"], room))
        else:
            want = {"probe": cfg["probe_max_tokens"], "needle": cfg["probe_max_tokens"], "compaction": cfg["summary_max_tokens"]}.get(purpose, cfg["max_tokens"])
        max_tokens, stubbed = self.fit_reply(want)
        body = {"model": cfg["model"], "messages": conv["messages"], "stream": True,
                "stream_options": {"include_usage": True}, "tools": TOOLS, "max_tokens": max_tokens}
        if side and cfg["probe_thinking"] in ("off", False):
            # Optional: probes and the summary with thinking off. The Qwen4 prompt's first line names the reasoning mode
            # ("Reasoning effort is set to ...", Qwen4ChatEncoder), so this switch costs one full re-prefill each time.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        res = None
        for attempt_no in range(1 + cfg["retries"]):
            self.check_stop()
            projected = self.projected()
            # Until the first answer the model may still be loading (38.5 GB, silent): wait up to the request timeout.
            stall = cfg["stall_timeout"] if self.state.get("wire_checked") else cfg["request_timeout"]
            res = stream_chat(cfg["base_url"], body, stall, cfg["request_timeout"])
            self.state["requests"] = self.state.get("requests", 0) + 1
            rec = self.request_record(res, purpose, attempt, projected, attempt_no)
            rec.update({"max_tokens": max_tokens, "stubbed_results": stubbed, "thinking_off": "chat_template_kwargs" in body,
                        "over_reservation": projected + max_tokens > cfg["context_limit"]})
            if not res["error"]:
                rec["unclosed_call_markup"] = unclosed_call_markup(res["content"])
                rec["tool_call_truncated"] = tool_call_truncated(purpose, res["finish_reason"], rec["completion_tokens"], max_tokens,
                                                                 len(res["tool_calls"]), len(res["content"].strip()), rec["unclosed_call_markup"])
                if rec["tool_call_truncated"]:
                    rec["integrity"] = [f for f in rec["integrity"] if f not in ("empty_reply", "thinking_unclosed")]
                    rec["flagged_text"] = rec["flagged_text"] or {"content_tail": res["content"][-600:], "reasoning_tail": res["reasoning"][-600:]}
            res["truncated_call"] = bool(rec.get("tool_call_truncated"))
            self.record(rec)
            if res["error"] and res["status"] is None:
                self.state["consecutive_errors"] = self.state.get("consecutive_errors", 0) + 1
                if self.state["consecutive_errors"] >= cfg["max_consecutive_errors"]:
                    self.record({"kind": "server_died", "consecutive_errors": self.state["consecutive_errors"], "last_error": res["error"]})
                    raise ServerDied(f"{self.state['consecutive_errors']} requests in a row got no answer (last: {res['error']})")
            elif not res["error"]:
                self.state["consecutive_errors"] = 0
            if not self.state["first_sample_done"] and self.sampler and not res["error"]:
                self.sampler.sample_now()      # the baseline reading right after the first turn
                self.state["first_sample_done"] = True
            if not res["error"] and not self.state.get("wire_checked"):
                missing = [name for name, ok in (("usage", res["usage"]), ("timings", res["timings"]),
                                                 ("usage.prompt_tokens_details.cached_tokens", rec["cached_tokens"] is not None)) if not ok]
                if missing:
                    raise WireError(f"the first answered request has no {', '.join(missing)}: the server does not speak the wire "
                                    "format this harness measures (stream_options.include_usage, finish-frame timings)")
                self.state["wire_checked"] = True
            if not res["error"]:
                usage = res["usage"] or {}
                conv["turns"] += 1
                conv["last_prompt"] = usage.get("prompt_tokens")
                conv["last_completion"] = usage.get("completion_tokens", 0)
                conv["after_compaction"] = False
                return res
            if attempt_no < cfg["retries"]:
                time.sleep(cfg["retry_wait"])
        return res

    def fit_reply(self, want):
        """max_tokens for the next request so prompt + reply stay inside the reserved context (the engine refuses a request
        that outgrows its caches when there is no room). Task turns always fit, because they compact first; a compaction
        or probe request at a full context gets less room, and when that is under 1,024 tokens the newest tool results
        (sent for the first time in this request) are replaced by a stub. Returns (max_tokens, results stubbed)."""
        conv, ctx = self.state["conv"], self.cfg["context_limit"]
        floor = min(1024, want)
        stubbed = 0
        while ctx - self.projected() - 64 < floor:
            fresh = [m for m in conv["messages"][conv["msgs_at_last"]:] if m["role"] == "tool" and len(m["content"]) > 200]
            if not fresh:
                break
            biggest = max(fresh, key=lambda m: len(m["content"]))
            biggest["content"] = f"[tool output of {len(biggest['content'])} characters dropped to fit the context]"
            stubbed += 1
        return max(floor, min(want, ctx - self.projected() - 64)), stubbed

    def request_record(self, res, purpose, attempt, projected, attempt_no):
        conv = self.state["conv"]
        usage = res["usage"] or {}
        timings = res["timings"] or {}
        prompt = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        completion = usage.get("completion_tokens")
        wall_decode = None
        if completion and completion > 1 and res["first_token_s"] is not None and res["last_token_s"] and res["last_token_s"] > res["first_token_s"]:
            wall_decode = (completion - 1) / (res["last_token_s"] - res["first_token_s"])
        failures = 0
        for call in res["tool_calls"]:
            try:
                if not isinstance(json.loads(call["arguments"] or "{}"), dict):
                    failures += 1
            except ValueError:
                failures += 1
        flags = [] if res["error"] else integrity_flags(res["content"], res["reasoning"], res["finish_reason"], res["tool_calls"], res["decode_errors"])
        if purpose in ("probe", "needle", "compaction") and "thinking_unclosed" in flags:
            # The side request's budget ran out inside its reasoning: a harness budget, not a model or engine defect.
            flags = ["probe_truncated" if f == "thinking_unclosed" else f for f in flags]
        return {"kind": "request", "purpose": purpose, "arm": conv["arm"], "conv": conv["index"], "turn": conv["turns"] + 1,
                "follow_up": conv["turns"] >= 1, "after_compaction": conv["after_compaction"], "attempt": attempt,
                "retry": attempt_no, "messages": len(conv["messages"]), "projected_tokens": projected,
                "http_status": res["status"], "error": res["error"], "refused": res["refused"], "timeout": res["timeout"],
                "prompt_tokens": prompt, "cached_tokens": cached,
                "cache_ratio": (cached / prompt) if (prompt and cached is not None) else None,
                "completion_tokens": completion, "prompt_n": timings.get("prompt_n"), "ttft_ms": timings.get("prompt_ms"),
                "prompt_tps": timings.get("prompt_per_second"), "decode_tps": timings.get("predicted_per_second"),
                "predicted_ms": timings.get("predicted_ms"), "wall_ttft_ms": res["wall_ttft_ms"], "wall_decode_tps": wall_decode,
                "wall_s": round(res["wall_s"], 3), "finish_reason": res["finish_reason"], "tool_calls": len(res["tool_calls"]),
                "tool_names": [c["name"] for c in res["tool_calls"]], "tool_json_failures": failures,
                "suspected_dropped_calls": 0 if res["error"] else int(suspected_dropped_call(res["content"], res["tool_calls"], res["finish_reason"])),
                "content_chars": len(res["content"]), "reasoning_chars": len(res["reasoning"]), "integrity": flags,
                "usage_present": res["usage"] is not None, "timings_present": res["timings"] is not None,
                "status_frames": res["status_frames"],
                # What tripped a flag, so a false positive can be judged: both ends of the content and the reasoning tail.
                "flagged_text": ({"content_head": res["content"][:300], "content_tail": res["content"][-600:],
                                  "reasoning_tail": res["reasoning"][-600:]} if flags else None)}

    # --- compaction ---------------------------------------------------------------------------------------------------

    def compact(self, reason, continue_prompt=None):
        conv = self.state["conv"]
        before = conv["last_prompt"]
        conv["messages"].append({"role": "user", "content": COMPACT_PROMPT})
        res = self.request("compaction")
        summary = "" if res["error"] else res["content"].strip()
        fallback = not summary
        if fallback:
            done = "; ".join(f"{t['folder']} ({t['ticket']}): {'tests passed' if t['passed'] else 'not finished'}" for t in conv["tasks_done"])
            summary = f"Tasks so far: {done or 'none'}."
        old_index = conv["index"]
        prefix = ("Summary of the work so far, written by you before the earlier conversation was compacted:\n\n"
                  f"{summary}\n\n---\n\n")
        new = self.new_conv(conv["arm"], prefix)
        self.record({"kind": "compaction", "arm": new["arm"], "reason": reason, "from_conv": old_index, "to_conv": new["index"],
                     "prompt_tokens_before": before, "summary_chars": len(summary), "summary_fallback": fallback,
                     "summary_error": res["error"], "mid_task": continue_prompt is not None})
        if continue_prompt is not None:
            self.append_user("Continue the task that was in progress when the conversation was compacted. It was:\n\n" + continue_prompt)
        self.save()
        self.progress(f"compaction ({reason}): conv {old_index} at {before} prompt tokens -> conv {new['index']}, summary {len(summary)} chars"
                      + (" (fallback)" if fallback else ""))

    # --- tasks --------------------------------------------------------------------------------------------------------

    def task_prompt(self, task, folder, index_label):
        return (f"## Task {index_label}: {task['title']}\nTicket: {task['ticket']}\nProject folder: `{folder}/`\n\n"
                f"{task['prompt']}\n\nRun the project's tests with run_tests before you finish.")

    def start_task(self, task, arm, round_no):
        prefix = "c" if arm == "control" else f"r{round_no}"
        folder = f"{prefix}-{task['id']}"
        self.state["current"] = {"task_id": task["id"], "arm": arm, "round": round_no, "folder": folder, "attempt": folder,
                                 "requests": 0, "tool_calls": 0, "json_failures": 0, "compactions": 0, "failures": 0,
                                 "nudges": 0, "last_finish": None, "prompt_sent": False, "start_seq": self.seq,
                                 "start_elapsed": self.elapsed(), "label": f"{task['id'][1:3]}" if arm == "main" else f"control {task['id'][1:3]}"}

    def run_task(self):
        cur = self.state["current"]
        task = self.by_id[cur["task_id"]]
        conv = self.state["conv"]
        prompt = self.task_prompt(task, cur["folder"], cur["label"])
        if not cur["prompt_sent"]:
            project = self.workspace.resolve(cur["folder"])
            shutil.rmtree(project, ignore_errors=True)
            copy_tree(os.path.join(task["dir"], "seed"), project)
            if self.must_compact(prompt):
                if self.queue_probes_before_compaction(conv):
                    return      # run() asks them now, where the context is fullest, then comes back to this task
                self.compact("task boundary")
            self.append_user(prompt)
            cur["prompt_sent"] = True
            self.save()
        reason = None
        while reason is None:
            conv = self.state["conv"]
            if cur.get("compact_next"):
                # The probes queued before this compaction have been asked; now compact.
                cur["compact_next"] = False
                cur["compactions"] += 1
                self.compact("mid task", continue_prompt=prompt)
                continue
            last = conv["messages"][-1]
            if cur.get("truncated_streak", 0) >= self.cfg.get("spiral_turns", 3):
                # The model keeps running out of max_tokens mid-call: stop this task instead of burning the session on it.
                reason = "truncation_spiral"
                break
            if last["role"] == "assistant" and not last.get("tool_calls"):
                if cur.get("last_truncated"):
                    cur["last_truncated"] = False
                    conv["messages"].append({"role": "user", "content": TRUNCATED_CALL_PROMPT})
                    self.save()
                    continue
                if (cur["last_finish"] == "length" or cur.get("last_suspect")) and cur["nudges"] < 2:
                    cur["nudges"] += 1
                    conv["messages"].append({"role": "user", "content": DROPPED_CALL_PROMPT if cur.get("last_suspect") else NUDGE_PROMPT})
                    cur["last_suspect"] = False
                    self.save()
                    continue
                reason = "done"
                break
            if self.budget_exhausted():
                reason = "session_budget"
                break
            if cur["requests"] >= self.cfg["task_max_requests"]:
                reason = "request_cap"
                break
            if self.must_compact():
                if cur["compactions"] >= self.cfg["task_max_compactions"]:
                    reason = "compaction_cap"
                    break
                if self.queue_probes_before_compaction(conv):
                    cur["compact_next"] = True
                    self.save()
                    return      # run() asks the probes, then comes back here and compacts
                cur["compactions"] += 1
                self.compact("mid task", continue_prompt=prompt)
                continue
            res = self.request("task", cur["attempt"])
            cur["requests"] += 1
            if res["error"]:
                cur["failures"] += 1
                self.save()
                if cur["failures"] > self.cfg["task_max_failures"]:
                    reason = "request_errors"
                continue
            self.absorb(res, cur)
        self.finish_task(task, cur, reason)

    def absorb(self, res, cur):
        """Appends the reply and the results of its tool calls, then checkpoints."""
        conv = self.state["conv"]
        msg = self.assistant_message(res)
        bad = self.strip_private(msg)
        conv["messages"].append(msg)
        conv["msgs_at_last"] = len(conv["messages"])
        cur["last_finish"] = res["finish_reason"]
        cur["last_suspect"] = suspected_dropped_call(res["content"], res["tool_calls"], res["finish_reason"])
        cur["last_truncated"] = bool(res.get("truncated_call"))
        cur["truncated_streak"] = cur.get("truncated_streak", 0) + 1 if cur["last_truncated"] else 0
        if cur["last_truncated"]:
            cur["last_suspect"] = False
        for call in msg.get("tool_calls", []):
            cur["tool_calls"] += 1
            if call["id"] in bad:
                cur["json_failures"] += 1
                text = (f"Error: the arguments of this call were not a valid JSON object, so it did not run. You sent: "
                        f"{bad[call['id']][:300]!r}. Send the call again with valid JSON.")
            else:
                text, _ = self.workspace.execute(call["function"]["name"], json.loads(call["function"]["arguments"] or "{}"))
            conv["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": text})
        self.save()

    def finish_task(self, task, cur, reason):
        incomplete = reason == "session_budget"
        project = self.workspace.resolve(cur["folder"])
        if incomplete:
            result = {"passed": False}
        elif reason == "truncation_spiral":
            result = {"passed": False, "reason": f"{cur.get('truncated_streak')} task turns in a row ran out of max_tokens mid-call"}
        else:
            result = grade(task, project, self.grade_root, self.cfg["test_timeout"])
        conv = self.state["conv"]
        self.record({"kind": "task_result", "arm": cur["arm"], "round": cur["round"], "conv": conv["index"], "task_id": task["id"],
                     "attempt": cur["attempt"], "reason": reason, "incomplete": incomplete, "passed": bool(result.get("passed")),
                     "grade": result, "requests": cur["requests"], "tool_calls": cur["tool_calls"],
                     "tool_json_failures": cur["json_failures"], "compactions_during": cur["compactions"],
                     "wall_s": round(self.elapsed() - cur["start_elapsed"], 1)})
        self.progress(f"{cur['attempt']}: {'PASS' if result.get('passed') else 'fail'} ({reason}), {cur['requests']} requests, "
                      f"{cur['tool_calls']} tool calls, conv {conv['index']} at {conv['last_prompt']} prompt tokens")
        self.state["current"] = None
        if not incomplete:
            conv["tasks_done"].append({"task_id": task["id"], "title": task["title"], "ticket": task["ticket"],
                                       "folder": cur["folder"], "passed": bool(result.get("passed"))})
            if conv["arm"] == "main":
                self.schedule_probes(conv)
        self.save()

    def queue_probes_before_compaction(self, conv):
        """Queues the probes this conversation has not asked yet, so a compaction does not drop them, and the needle, asked
        here where the context is fullest. True when it queued any."""
        if conv["arm"] != "main" or not conv["tasks_done"]:
            return False
        before = len(self.state["pending_probes"])
        self.schedule_probes(conv, final=True)
        if not conv.get("needle_done"):
            conv["needle_done"] = True
            self.state["pending_probes"].append({"probe": "needle", "conv": conv["index"], "expected": [conv["codename"]], "prompt": NEEDLE_PROMPT})
        self.save()
        return len(self.state["pending_probes"]) > before

    def schedule_probes(self, conv, final=False):
        """After a task: the ticket probe once a conversation holds recall_after tasks, the decision probe one task after
        the ambiguous-spec task. final (a compaction is next): whatever this conversation has not asked yet."""
        done = conv["tasks_done"]
        want_ticket = len(done) == self.cfg["recall_after"] or (final and len(done) >= 2)
        if self.cfg["recall_after"] and want_ticket and not conv["r01_done"] and "ticket" in self.probes:
            conv["r01_done"] = True
            first = done[0]
            self.state["pending_probes"].append({"probe": "ticket", "conv": conv["index"], "expected": [first["ticket"]],
                                                 "prompt": self.probes["ticket"]["prompt"].format(title=first["title"], folder=first["folder"])})
        decided = [t for t in (done if final else done[:-1]) if self.by_id[t["task_id"]].get("recall_decision")]
        if decided and not conv["r02_done"] and "decision" in self.probes:
            choice = read_decision(self.workspace.resolve(decided[-1]["folder"]))
            conv["r02_done"] = True
            if choice:
                self.state["pending_probes"].append({"probe": "decision", "conv": conv["index"], "expected": [choice],
                                                     "prompt": self.probes["decision"]["prompt"].format(folder=decided[-1]["folder"])})
            else:
                self.record({"kind": "probe_skipped", "probe": "decision", "conv": conv["index"], "why": "no recorded decision"})

    # --- probes -------------------------------------------------------------------------------------------------------

    def run_probe(self, probe):
        """Asks one probe. It leaves the pending list in the same checkpoint as its answer, so a resume never asks twice."""
        conv = self.state["conv"]
        pending = self.state["pending_probes"]
        if conv is None or conv["index"] != probe["conv"]:
            self.record({"kind": "probe_skipped", "probe": probe["probe"], "conv": probe["conv"], "why": "conversation was compacted"})
            self.state["pending_probes"] = [p for p in pending if p is not probe]
            self.save()
            return
        if conv["messages"][-1].get("content") != probe["prompt"]:
            conv["messages"].append({"role": "user", "content": probe["prompt"]})
        answer, error, truncated = None, None, False
        for _ in range(3):
            res = self.request("needle" if probe["probe"] == "needle" else "probe")
            if res["error"]:
                error = res["error"]
                break
            msg = self.assistant_message(res)
            self.strip_private(msg)
            conv["messages"].append(msg)
            conv["msgs_at_last"] = len(conv["messages"])
            if not msg.get("tool_calls"):
                answer = res["content"]
                truncated = res["finish_reason"] == "length" and not answer.strip()
                break
            for call in msg["tool_calls"]:
                conv["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": NO_TOOLS_RESULT})
        correct = None if truncated else probe_correct(probe["probe"], answer or "", probe["expected"])
        self.record({"kind": "probe", "probe": probe["probe"], "conv": conv["index"], "expected": probe["expected"],
                     "answer": (answer or "")[:400], "correct": correct, "truncated": truncated, "error": error})
        self.state["pending_probes"] = [p for p in pending if p is not probe]
        self.save()
        self.progress(f"probe {probe['probe']}: {'TRUNCATED' if truncated else 'correct' if correct else 'WRONG'} (expected {probe['expected'][0]!r}, got {(answer or error or '')[:60]!r})")

    # --- the run ------------------------------------------------------------------------------------------------------

    def run(self):
        st = self.state
        while not st["finished"]:
            self.check_stop()
            if st["pending_probes"]:
                self.run_probe(st["pending_probes"][0])
                continue
            if st["current"]:
                self.run_task()
                continue
            if st["phase"] == "control":
                ids = self.cfg["control_tasks"]
                if st["control_pos"] < len(ids):
                    self.new_conv("control")
                    self.start_task(self.by_id[ids[st["control_pos"]]], "control", 0)
                    st["control_pos"] += 1
                    self.save()
                    continue
                st["phase"] = "main"
                st["conv"] = None
                self.save()
                continue
            if st["phase"] == "main":
                order = self.cfg["main_tasks"]
                stop = self.budget_exhausted()
                if not stop and self.cfg["max_rounds"] and st["round"] > self.cfg["max_rounds"]:
                    stop = "max_rounds"
                if stop:
                    st["phase"] = "final"
                    st["stop_reason"] = stop
                    self.save()
                    continue
                if st["conv"] is None or st["conv"]["arm"] != "main":
                    self.new_conv("main")
                self.start_task(self.by_id[order[st["task_pos"]]], "main", st["round"])
                st["task_pos"] += 1
                if st["task_pos"] >= len(order):
                    st["task_pos"], st["round"] = 0, st["round"] + 1
                self.save()
                continue
            if st["phase"] == "final":
                conv = st["conv"]
                if conv is not None and conv["arm"] == "main" and len(conv["messages"]) > 1 and not st.get("needle_done"):
                    st["needle_done"] = True
                    self.run_probe({"probe": "needle", "conv": conv["index"], "expected": [conv["codename"]], "prompt": NEEDLE_PROMPT})
                st["finished"] = True
                self.record({"kind": "session_end", "stop_reason": st["stop_reason"], "requests": st.get("requests", 0)})
                self.save()


def probe_correct(kind, answer, expected):
    text = answer.strip().strip("`*_ .\"'").lower()
    if kind == "decision":
        words = set(re.findall(r"\b(first|last)\b", text))
        return words == {expected[0]}
    if kind == "ticket":
        tickets = set(re.findall(r"\b[a-z]{2,5}-\d{4}\b", text))
        return tickets == {expected[0].lower()}
    return expected[0].lower() in text


# ----------------------------------------------------------------------------------------------------------------------
# Verdicts and report
# ----------------------------------------------------------------------------------------------------------------------

def _read_jsonl(path):
    rows = []
    if os.path.exists(path):
        for line in read_text(path).splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def percentile(values, pct):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * pct / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def _verdict(name, status, value, threshold, detail=""):
    return {"name": name, "status": status, "value": value, "threshold": threshold, "detail": detail}


def _median(values):
    return statistics.median(values) if values else None


def _theil_sen_per_hour(points, cap=300):
    """Theil-Sen slope of (seconds, value) points in units per hour (subsampled to about cap points); None below 3 points."""
    if len(points) < 3:
        return None
    pts = points[::max(1, len(points) // cap)]
    slopes = [(v2 - v1) / (t2 - t1) for i, (t1, v1) in enumerate(pts) for t2, v2 in pts[i + 1:] if t2 > t1]
    return statistics.median(slopes) * 3600.0 if slopes else None


def _sample_time(s):
    """A reading's time on the session clock (the mock supplies a simulated clock, sim_t)."""
    return s.get("sim_t", s.get("t"))


def memory_verdicts(samples, th, legacy):
    """vram_flat and rss_growth over the whole session, cut in thirds by time: the first third is warm-up (experts load on
    first use, the allocator's high-water mark steps up), and the maximum of the last third is compared with the maximum
    of the middle third. Allocator memory is a high-water mark that steps and then stays, and an oscillation with a period
    under a third of the run reaches the same peak in both thirds, so both pass; a steady leak raises the last third's
    peak by its rate times the time between thirds and fails. A run shorter than memory_min_hours, or with fewer than
    memory_min_samples_per_third readings in a third, reads NO DATA. Medians per third, the band after warm-up and a
    Theil-Sen slope over the last half are reported and do not gate; so are the previous verdict's numbers.
    Returns (verdicts, judged)."""
    timed = sorted((s for s in samples if _sample_time(s) is not None), key=_sample_time)
    old = {v["name"]: v for v in legacy}
    need_h, need_n = th["memory_min_hours"], int(th["memory_min_samples_per_third"])
    vram_limit = f"last-third high-water < middle-third high-water + {th['vram_highwater_growth_mib']:.0f} MiB and + {th['vram_highwater_growth_pct']}%"
    rss_limit = f"last-third high-water < middle-third high-water + {th['rss_highwater_growth_mib']:.0f} MiB"
    span = (_sample_time(timed[-1]) - _sample_time(timed[0])) if len(timed) > 1 else 0.0
    if span < need_h * 3600:
        why = f"run too short to judge memory: {span / 3600:.2f} h of readings, at least {need_h} h needed"
        return [_verdict("vram_flat", "NO DATA", why, vram_limit), _verdict("rss_growth", "NO DATA", why, rss_limit)], False
    t0 = _sample_time(timed[0])
    b1, b2, half = t0 + span / 3.0, t0 + 2 * span / 3.0, t0 + span / 2.0

    def judge(series, label):
        first = [v for t, v in series if t < b1]
        mid = [v for t, v in series if b1 <= t < b2]
        last = [v for t, v in series if t >= b2]
        if len(mid) < need_n or len(last) < need_n:
            return None, None, f"{label}: too few readings ({len(mid)} middle, {len(last)} last; {need_n} per third needed)"
        hm, hl = max(mid), max(last)
        slope = _theil_sen_per_hour([(t - t0, v) for t, v in series if t >= half])
        text = (f"{label}: high-water {hm:.0f} -> {hl:.0f} MiB ({hl - hm:+.0f}); medians by third "
                f"{_median(first) if first else float('nan'):.0f} / {_median(mid):.0f} / {_median(last):.0f}; "
                f"band after warm-up {min(mid + last):.0f}-{max(mid + last):.0f}; Theil-Sen slope of the last half "
                + (f"{slope:+.0f} MiB/h (information)" if slope is not None else "n/a"))
        return hm, hl, text

    out, judged = [], True
    cards = sorted({g["index"] for s in timed for g in (s.get("gpus") or [])})
    oks, texts, nodata = [], [], not cards
    for idx in cards:
        hm, hl, text = judge([(_sample_time(s), g["mem_used_mib"]) for s in timed for g in (s.get("gpus") or []) if g["index"] == idx], f"gpu{idx}")
        texts.append(text)
        if hm is None:
            nodata = True
            continue
        oks.append(hl - hm < th["vram_highwater_growth_mib"] and (hl - hm) / hm * 100 < th["vram_highwater_growth_pct"])
    legacy_text = f"previous verdict: {old['vram_flat']['status']} ({old['vram_flat']['value']})" if "vram_flat" in old else ""
    out.append(_verdict("vram_flat", "NO DATA" if nodata else ("PASS" if all(oks) else "FAIL"),
                        "; ".join(texts) or "no GPU readings", vram_limit, legacy_text))
    judged = judged and not nodata
    series = [(_sample_time(s), s["rss_anon_mib"]) for s in timed if s.get("rss_anon_mib") is not None]
    legacy_text = f"previous verdict: {old['rss_growth']['status']} ({old['rss_growth']['value']})" if "rss_growth" in old else ""
    vm = [s["rss_mib"] for s in timed if s.get("rss_mib") is not None]
    if vm:
        legacy_text += f"; VmRSS {min(vm):.0f}-{max(vm):.0f} MiB"
    if series:
        hm, hl, text = judge(series, "RssAnon")
        status = "NO DATA" if hm is None else ("PASS" if hl - hm < th["rss_highwater_growth_mib"] else "FAIL")
    else:
        status, text = "NO DATA", "no RssAnon readings (pass --server-pid)"
    out.append(_verdict("rss_growth", status, text, rss_limit, legacy_text))
    return out, judged and status != "NO DATA"


def build_summary(out_dir, events_path=None, overrides=None):
    """The verdicts of a run, from its events.jsonl and samples.jsonl (events_path may name another events file; its
    samples.jsonl is read from the same folder)."""
    events_path = events_path or os.path.join(out_dir, "events.jsonl")
    events = _read_jsonl(events_path)
    samples = _read_jsonl(os.path.join(os.path.dirname(os.path.abspath(events_path)), "samples.jsonl"))
    start = next((e for e in events if e["kind"] == "session_start"), None)
    if start is None:
        raise SystemExit(f"{events_path}: no session_start record")
    th = dict(DEFAULT_THRESHOLDS, **start["thresholds"])
    th.update(overrides or {})
    cfg = start["config"]
    requests = [e for e in events if e["kind"] == "request"]
    ok = [r for r in requests if not r["error"]]
    results = [e for e in events if e["kind"] == "task_result"]
    compactions = [e for e in events if e["kind"] == "compaction"]
    probes = [e for e in events if e["kind"] == "probe"]
    verdicts = []

    # 1. Quality against the control arm.
    control_ids = cfg["control_tasks"]
    control = [r for r in results if r["arm"] == "control" and not r["incomplete"]]
    main_compactions = [c for c in compactions if c.get("arm", "main") == "main"]
    first_compaction_seq = main_compactions[0]["seq"] if main_compactions else None
    late = [r for r in results if r["arm"] == "main" and not r["incomplete"] and r["task_id"] in control_ids
            and first_compaction_seq is not None and r["seq"] > first_compaction_seq]
    control_passed = sum(r["passed"] for r in control)
    if len(control) < len(control_ids) or not late:
        verdicts.append(_verdict("quality_vs_control", "NO DATA", f"control {len(control)}/{len(control_ids)} run, late attempts {len(late)}",
                                 f">= control - {th['quality_tolerance_tasks']}", "needs the full control arm and late-session attempts of the same tasks"))
    else:
        late_rate = sum(r["passed"] for r in late) / len(late)
        late_equiv = late_rate * len(control_ids)
        need = control_passed - th["quality_tolerance_tasks"]
        verdicts.append(_verdict("quality_vs_control", "PASS" if late_equiv >= need else "FAIL",
                                 f"late {late_equiv:.2f}/{len(control_ids)} ({sum(r['passed'] for r in late)}/{len(late)} attempts) vs control {control_passed}/{len(control_ids)}",
                                 f">= {need}", "late = main-arm attempts of the control tasks after the first compaction"))

    # 2. Decode speed per quarter.
    main_ok = [r for r in ok if r["arm"] == "main" and (r["completion_tokens"] or 0) >= th["min_decode_tokens"] and (r["decode_tps"] or 0) > 0]
    quarters = []
    if len(main_ok) >= 8:
        n = len(main_ok)
        for q in range(4):
            chunk = main_ok[q * n // 4:(q + 1) * n // 4]
            quarters.append({"quarter": q + 1, "requests": len(chunk), "median_decode_tps": statistics.median(r["decode_tps"] for r in chunk),
                             "median_wall_decode_tps": statistics.median([r["wall_decode_tps"] for r in chunk if r["wall_decode_tps"]] or [0]),
                             "median_prompt_tokens": statistics.median(r["prompt_tokens"] or 0 for r in chunk)})
        ratio = quarters[3]["median_decode_tps"] / quarters[0]["median_decode_tps"]
        verdicts.append(_verdict("decode_speed_stability", "PASS" if ratio >= th["decode_ratio"] else "FAIL",
                                 f"Q4/Q1 = {ratio:.3f} ({quarters[0]['median_decode_tps']:.1f} -> {quarters[3]['median_decode_tps']:.1f} tok/s)",
                                 f">= {th['decode_ratio']}"))
    else:
        verdicts.append(_verdict("decode_speed_stability", "NO DATA", f"{len(main_ok)} timed main-arm requests", f">= {th['decode_ratio']}", "needs 8"))

    # 3. Cache reuse on follow-up turns (the first request of every conversation, including the one after a compaction, is
    # excluded). Gated on reuse = cached_tokens / the previous prompt of the same conversation (capped at 1): that prompt is a
    # prefix of this one, so an engine that keeps the conversation reuses all of it. cached/prompt is reported too, but it
    # cannot gate: a turn that appends a 3k-token file to a 6k-token conversation is at most 67% cached with perfect reuse.
    # A follow-up whose previous request in the conversation used another thinking mode is a mode switch: the Qwen4 prompt
    # starts with "Reasoning effort is set to ...", so the whole prefix changes and one full re-prefill is the engine's
    # expected cost. Switches are counted and timed apart and do not gate. Records without thinking_off (older harness)
    # count as thinking on.
    last_prompt, last_mode = {}, {}
    switches = []
    for r in ok:
        prev = last_prompt.get(r["conv"])
        mode = bool(r.get("thinking_off"))
        reuse = (min(1.0, r["cached_tokens"] / prev) if (r["follow_up"] and prev and r["cached_tokens"] is not None) else None)
        r["mode_switch"] = reuse is not None and r["conv"] in last_mode and last_mode[r["conv"]] != mode
        r["reuse"] = None if r["mode_switch"] else reuse
        if r["mode_switch"]:
            r["switch_reuse"] = reuse
            switches.append(r)
        if r["prompt_tokens"]:
            last_prompt[r["conv"]] = r["prompt_tokens"]
        last_mode[r["conv"]] = mode
    follow = [r for r in ok if r["reuse"] is not None]
    if len(follow) >= 5:
        low = [r for r in follow if r["reuse"] < th["cache_ratio"]]
        frac = len(low) / len(follow)
        raw = [r["cache_ratio"] for r in follow if r["cache_ratio"] is not None]
        verdicts.append(_verdict("cache_reuse", "PASS" if frac <= th["cache_allow_fraction"] else "FAIL",
                                 f"{len(follow) - len(low)}/{len(follow)} follow-ups reuse >= {th['cache_ratio']} of the previous prompt "
                                 f"(median reuse {statistics.median(r['reuse'] for r in follow):.3f}; cached/prompt median {statistics.median(raw):.3f}, "
                                 f"{sum(1 for x in raw if x >= th['cache_ratio'])}/{len(raw)} >= {th['cache_ratio']})",
                                 f"<= {th['cache_allow_fraction']:.0%} below", "worst: " + ", ".join(f"seq {r['seq']} {r['reuse']:.2f}" for r in sorted(low, key=lambda r: r['reuse'])[:5])))
    else:
        verdicts.append(_verdict("cache_reuse", "NO DATA", f"{len(follow)} follow-ups with usage", f">= {th['cache_ratio']}", "needs 5"))
    switch_ttft = [r["ttft_ms"] for r in switches if (r["ttft_ms"] or 0) > 0]
    mode_switches = {"count": len(switches),
                     "median_reuse": statistics.median(r["switch_reuse"] for r in switches) if switches else None,
                     "median_ttft_ms": statistics.median(switch_ttft) if switch_ttft else None,
                     "max_ttft_ms": max(switch_ttft) if switch_ttft else None,
                     "rows": [{"seq": r["seq"], "conv": r["conv"], "purpose": r["purpose"], "thinking_off": bool(r.get("thinking_off")),
                               "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"], "ttft_ms": r["ttft_ms"]} for r in switches]}

    # 4. Time to first token on cache-hit turns.
    # A prompt_ms of 0 or less is an untimed reply (TextUsage reports 0 then), not a fast one.
    hits = [r for r in follow if r["reuse"] >= th["cache_ratio"] and (r["ttft_ms"] or 0) > 0]
    if hits:
        p = percentile([r["ttft_ms"] for r in hits], th["ttft_percentile"])
        pn = [r["prompt_n"] for r in hits if r["prompt_n"] is not None]
        pt = [r["prompt_tps"] for r in hits if r["prompt_tps"]]
        verdicts.append(_verdict("ttft_cache_hits", "PASS" if p < th["ttft_ms"] else "FAIL",
                                 f"p{th['ttft_percentile']} {p:.0f} ms, max {max(r['ttft_ms'] for r in hits):.0f} ms over {len(hits)} turns",
                                 f"< {th['ttft_ms']:.0f} ms",
                                 (f"new prompt tokens p50 {percentile(pn, 50):.0f} / p95 {percentile(pn, 95):.0f}; " if pn else "")
                                 + (f"prefill tok/s p50 {percentile(pt, 50):.0f} / p5 {percentile(pt, 5):.0f}" if pt else "")))
    else:
        verdicts.append(_verdict("ttft_cache_hits", "NO DATA", "no timed cache-hit turn", f"< {th['ttft_ms']:.0f} ms"))

    # 5. Tool calls: malformed arguments that reached the wire, plus calls the engine's parser dropped (seen as call markup in
    # the content, or a tool_calls finish with no call).
    calls = sum(r["tool_calls"] for r in ok)
    malformed = sum(r["tool_json_failures"] for r in ok)
    dropped = sum(r.get("suspected_dropped_calls", 0) for r in ok)
    bad = malformed + dropped
    allowed = max(1, int(th["tool_json_fraction"] * (calls + dropped)))
    if calls or dropped:
        verdicts.append(_verdict("tool_call_json", "PASS" if bad <= allowed else "FAIL",
                                 f"{malformed} malformed + {dropped} suspected dropped of {calls + dropped} calls", f"<= {allowed}"))
    else:
        verdicts.append(_verdict("tool_call_json", "NO DATA", "no tool calls", f"<= {allowed}"))

    # Truncated tool calls, from the record or (older files) from finish_reason, completion and max_tokens.
    for r in ok:
        if "tool_call_truncated" not in r:
            content = ((r.get("flagged_text") or {}).get("content_tail") or "")
            r["tool_call_truncated"] = tool_call_truncated(r.get("purpose"), r.get("finish_reason"), r.get("completion_tokens"),
                                                           r.get("max_tokens"), r.get("tool_calls", 0), r.get("content_chars", 0),
                                                           unclosed_call_markup(content))
        if r["tool_call_truncated"]:
            r["integrity"] = [f for f in r["integrity"] if f not in ("empty_reply", "thinking_unclosed")]
    task_turns = [r for r in ok if r.get("purpose") == "task"]
    truncated = [r for r in task_turns if r["tool_call_truncated"]]
    per_conv = {}
    for r in truncated:
        per_conv[r["conv"]] = per_conv.get(r["conv"], 0) + 1
    spirals = [e for e in results if e.get("reason") == "truncation_spiral"]
    if task_turns:
        share = len(truncated) / len(task_turns)
        verdicts.append(_verdict("budget_truncation", "PASS" if share <= th["budget_truncation_fraction"] else "FAIL",
                                 f"{len(truncated)} of {len(task_turns)} task turns ran out of max_tokens with no tool call ({share:.1%})",
                                 f"<= {th['budget_truncation_fraction']:.0%}",
                                 (f"by conversation: {per_conv}; " if per_conv else "") + f"tasks stopped by a truncation spiral: {len(spirals)}; "
                                 f"length stops with no call and a short preamble (under 400 characters, not counted; possibly a call "
                                 f"dropped after some text): {sum(1 for r in task_turns if not r['tool_call_truncated'] and r.get('finish_reason') == 'length' and not r.get('tool_calls') and 0 < r.get('content_chars', 0) < 400)}"))
    else:
        verdicts.append(_verdict("budget_truncation", "NO DATA", "no task turns", f"<= {th['budget_truncation_fraction']:.0%}"))

    # 6. Output integrity.
    flagged = [r for r in ok if [f for f in r["integrity"] if f != "probe_truncated"]]
    kinds = {}
    for r in flagged:
        for f in r["integrity"]:
            kinds[f] = kinds.get(f, 0) + 1
    truncated_side = sum(1 for r in ok if "probe_truncated" in r["integrity"])
    verdicts.append(_verdict("output_integrity", ("PASS" if not flagged else "FAIL") if ok else "NO DATA",
                             f"{len(flagged)} flagged replies of {len(ok)} {kinds if kinds else ''}".strip(), "0",
                             f"{truncated_side} probe/needle/summary replies cut inside their reasoning (probe_truncated, reported, not gated)"
                             if truncated_side else ""))

    # 7, 8. HTTP errors / refusals and timeouts.
    errors = [r for r in requests if r["error"] and not r["timeout"]]
    timeouts = [r for r in requests if r["timeout"]]
    verdicts.append(_verdict("http_errors", ("PASS" if not errors else "FAIL") if requests else "NO DATA",
                             f"{len(errors)} ({sum(r['refused'] for r in errors)} refused before streaming)", "0",
                             "; ".join(f"seq {r['seq']}: {r['error'][:120]}" for r in errors[:3])))
    verdicts.append(_verdict("timeouts", ("PASS" if not timeouts else "FAIL") if requests else "NO DATA", f"{len(timeouts)}", "0"))

    # 9, 10. Memory after a warm-up. The engine maps the GGUF and loads an expert the first time it is routed (the device expert
    # cache fills the same way), so memory rises during the first part of a session by design. The baseline is the first
    # reading after the warm-up: the Nth request when warmup_requests is set, else the end of the warmup_tasks-th main-arm
    # task. The reading after the first turn is reported beside it.
    legacy = []
    first_seq = min((r["seq"] for r in ok), default=None)
    if th["warmup_requests"]:
        nth = [r["seq"] for r in requests][int(th["warmup_requests"]) - 1:int(th["warmup_requests"])]
        warm_seq, warm_what = (nth[0] if nth else None), f"request {int(th['warmup_requests'])}"
    else:
        main_results = [r["seq"] for r in results if r["arm"] == "main"]
        n = int(th["warmup_tasks"])
        warm_seq = main_results[n - 1] if n and len(main_results) >= n else (first_seq if not n else None)
        warm_what = f"main-arm task {n}" if n else "the first turn"
    first_gpu = next((s for s in samples if first_seq is not None and s.get("seq", 0) >= first_seq and s.get("gpus")), None)
    after = [s for s in samples if warm_seq is not None and s.get("seq", 0) >= warm_seq and s.get("gpus")]
    vram_rows = []
    if after:
        base = {g["index"]: g["mem_used_mib"] for g in after[0]["gpus"]}
        first = {g["index"]: g["mem_used_mib"] for g in first_gpu["gpus"]} if first_gpu else {}
        worst = 0.0
        for idx, b in base.items():
            vals = [g["mem_used_mib"] for s in after for g in s["gpus"] if g["index"] == idx]
            dev = max(abs(v - b) for v in vals) / b * 100 if b else 0.0
            worst = max(worst, dev)
            vram_rows.append({"gpu": idx, "first_turn_mib": first.get(idx), "baseline_mib": b, "min_mib": min(vals), "max_mib": max(vals),
                              "max_dev_pct": round(dev, 2)})
        legacy.append(_verdict("vram_flat", "PASS" if worst <= th["vram_pct"] else "FAIL",
                                 ", ".join(f"gpu{r['gpu']} {r['baseline_mib']:.0f}->{r['max_mib']:.0f} MiB ({r['max_dev_pct']}%)" for r in vram_rows),
                                 f"within {th['vram_pct']}% after warm-up",
                                 f"warm-up ends at {warm_what} (seq {warm_seq}); after the first turn: "
                                 + ", ".join(f"gpu{r['gpu']} {r['first_turn_mib']:.0f} MiB" for r in vram_rows if r["first_turn_mib"] is not None)))
    else:
        legacy.append(_verdict("vram_flat", "NO DATA", f"no GPU samples after the warm-up ({warm_what})", f"within {th['vram_pct']}%"))

    # The gate is RssAnon (heap and other anonymous memory): VmRSS also counts the mapped GGUF pages the experts touch.
    key = "rss_anon_mib"
    first_rss = next((s for s in samples if first_seq is not None and s.get("seq", 0) >= first_seq and s.get(key) is not None), None)
    rss = [s for s in samples if warm_seq is not None and s.get("seq", 0) >= warm_seq and s.get(key) is not None]
    rss_detail = {}
    if rss:
        growth = max(s[key] for s in rss) - rss[0][key]
        vm = [s["rss_mib"] for s in rss if s.get("rss_mib") is not None]
        rss_detail = {"first_turn_rss_anon_mib": first_rss[key] if first_rss else None, "warm_rss_anon_mib": rss[0][key],
                      "max_rss_anon_mib": max(s[key] for s in rss), "warm_vmrss_mib": vm[0] if vm else None, "max_vmrss_mib": max(vm) if vm else None}
        legacy.append(_verdict("rss_growth", "PASS" if growth < th["rss_growth_mib"] else "FAIL",
                                 f"RssAnon {rss[0][key]:.0f} -> max {max(s[key] for s in rss):.0f} MiB (+{growth:.0f}) after warm-up",
                                 f"< {th['rss_growth_mib']:.0f} MiB",
                                 f"warm-up ends at {warm_what}; RssAnon after the first turn {first_rss[key] if first_rss else float('nan'):.0f} MiB; "
                                 + (f"VmRSS {vm[0]:.0f} -> max {max(vm):.0f} MiB" if vm else "")))
    else:
        legacy.append(_verdict("rss_growth", "NO DATA", f"no RssAnon samples after the warm-up ({warm_what}; pass --server-pid)",
                                 f"< {th['rss_growth_mib']:.0f} MiB"))

    memory, memory_judged = memory_verdicts(samples, th, legacy)
    verdicts.extend(memory)

    # Server alive: the run stopped because requests kept getting no answer.
    died = [e for e in events if e["kind"] == "server_died"]
    verdicts.append(_verdict("server_alive", "FAIL" if died else "PASS",
                             f"server died after {died[0]['consecutive_errors']} unanswered requests in a row" if died else "answered throughout",
                             "no run of unanswered requests", died[0]["last_error"][:160] if died else ""))

    # 11. Recall probes and the final needle.
    truncated_probes = [p for p in probes if p.get("truncated")]
    answered = [p for p in probes if not p.get("truncated")]
    if answered:
        wrong = [p for p in answered if not p["correct"]]
        verdicts.append(_verdict("recall", "PASS" if not wrong else "FAIL", f"{len(answered) - len(wrong)}/{len(answered)} correct "
                                 f"({sum(1 for p in answered if p['probe'] == 'needle')} needle; {len(truncated_probes)} truncated, not scored)", "all",
                                 "; ".join(f"{p['probe']} expected {p['expected'][0]!r} got {p['answer'][:60]!r}" for p in wrong[:3])))
    else:
        verdicts.append(_verdict("recall", "NO DATA", f"no answered probe ({len(truncated_probes)} truncated)", "all"))

    # 12. The soak must cross compactions.
    verdicts.append(_verdict("compactions", "PASS" if len(compactions) >= th["min_compactions"] else "FAIL",
                             f"{len(compactions)}", f">= {th['min_compactions']}"))

    main_done = [r for r in results if r["arm"] == "main" and not r["incomplete"]]
    per_task = {}
    for r in results:
        if r["incomplete"]:
            continue
        row = per_task.setdefault(r["task_id"], {"main_attempts": 0, "main_passed": 0, "control": None})
        if r["arm"] == "control":
            row["control"] = r["passed"]
        else:
            row["main_attempts"] += 1
            row["main_passed"] += int(r["passed"])
    convs = {}
    for r in ok:
        c = convs.setdefault(r["conv"], {"conv": r["conv"], "arm": r["arm"], "requests": 0, "max_prompt_tokens": 0})
        c["requests"] += 1
        c["max_prompt_tokens"] = max(c["max_prompt_tokens"], r["prompt_tokens"] or 0)
    end = next((e for e in reversed(events) if e["kind"] == "session_end"), None)
    # FAIL when a verdict failed; INCOMPLETE when nothing failed but something could not be judged (a short or partial run).
    if any(v["status"] == "FAIL" for v in verdicts):
        overall = "FAIL"
    elif any(v["status"] != "PASS" for v in verdicts):
        overall = "INCOMPLETE"
    else:
        overall = "PASS"
    notes = []
    if end is None:
        died = any(e["kind"] == "server_died" for e in events)
        notes.append("partial run: it stopped early (" + ("the server died" if died else "STOP file, signal or interruption")
                     + ") and was not resumed to its end")
    if not memory_judged:
        notes.append("too short to judge memory: " + "; ".join(v["value"] for v in memory if v["status"] == "NO DATA"))
    return {
        "overall": overall, "notes": notes, "verdicts": verdicts, "thresholds": th, "config": cfg,
        "totals": {"requests": len(requests), "ok_requests": len(ok), "elapsed_h": round(events[-1]["elapsed_s"] / 3600, 3) if events else 0,
                   "conversations": len(convs), "compactions": len(compactions), "tool_calls": calls,
                   "main_pass_rate": (sum(r["passed"] for r in main_done) / len(main_done)) if main_done else None,
                   "main_attempts": len(main_done), "control_passed": control_passed, "control_run": len(control),
                   "finished": end is not None, "stop_reason": end["stop_reason"] if end else None,
                   "usage_missing": sum(1 for r in ok if not r["usage_present"]), "timings_missing": sum(1 for r in ok if not r["timings_present"]),
                   "over_reservation": sum(1 for r in requests if r.get("over_reservation")),
                   "stubbed_results": sum(r.get("stubbed_results", 0) for r in requests)},
        "quarters": quarters, "per_task": per_task, "conversations": list(convs.values()), "vram": vram_rows,
        "rss": rss_detail, "warmup_end_seq": warm_seq, "mode_switches": mode_switches,
        "probes": [dict({k: p[k] for k in ("probe", "conv", "expected", "answer", "correct")}, truncated=bool(p.get("truncated"))) for p in probes],
        "compaction_events": [{k: c[k] for k in ("seq", "reason", "from_conv", "to_conv", "prompt_tokens_before", "summary_chars", "summary_fallback", "mid_task")} for c in compactions],
    }


def write_report(summary, out_dir, suffix=""):
    write_text(os.path.join(out_dir, f"summary{suffix}.json"), json.dumps(summary, indent=2))
    t, cfg = summary["totals"], summary["config"]
    lines = [f"# Qwen4 long-session soak: {summary['overall']}", ""] + [f"> {n}" for n in summary.get("notes", [])] + ["",
             f"- Server `{cfg['base_url']}`, model `{cfg['model']}`, context limit {cfg['context_limit']}, max_tokens {cfg['max_tokens']}",
             f"- {t['requests']} requests ({t['ok_requests']} ok) over {t['elapsed_h']} h, {t['conversations']} conversations, "
             f"{t['compactions']} compactions, {t['tool_calls']} tool calls; finished: {t['finished']} ({t['stop_reason']})",
             f"- Main-arm pass rate: " + (f"{t['main_pass_rate']:.1%} of {t['main_attempts']} attempts" if t["main_pass_rate"] is not None else "n/a")
             + f"; control arm {t['control_passed']}/{t['control_run']}",
             f"- Replies without usage: {t['usage_missing']}; without timings: {t['timings_missing']}; requests whose prompt + "
             f"max_tokens passed the reserved context: {t['over_reservation']}; tool results stubbed to fit: {t['stubbed_results']}", "",
             "## Verdicts", "", "| Verdict | Status | Value | Threshold | Detail |", "|---|---|---|---|---|"]
    for v in summary["verdicts"]:
        lines.append(f"| {v['name']} | {v['status']} | {v['value']} | {v['threshold']} | {v['detail']} |".replace("\n", " "))
    ms = summary.get("mode_switches") or {}
    if ms.get("count"):
        lines += ["", "## Thinking-mode switches (excluded from cache_reuse)", "",
                  f"{ms['count']} follow-ups used another thinking mode than the request before them, so the engine re-prefilled the "
                  f"whole prompt: median reuse {ms['median_reuse']:.2f}, time to first token median "
                  + (f"{ms['median_ttft_ms']:.0f} ms, max {ms['max_ttft_ms']:.0f} ms." if ms.get("median_ttft_ms") is not None else "n/a."),
                  "", "| Seq | Conv | Purpose | Thinking off | Prompt tokens | Cached | TTFT ms |", "|---|---|---|---|---|---|---|"]
        for r in ms["rows"]:
            lines.append(f"| {r['seq']} | {r['conv']} | {r['purpose']} | {r['thinking_off']} | {r['prompt_tokens']} | {r['cached_tokens']} | {r['ttft_ms']} |")
    if summary["quarters"]:
        lines += ["", "## Decode speed per quarter (main arm)", "", "| Quarter | Requests | Median decode tok/s (timings) | Median wall decode tok/s | Median prompt tokens |", "|---|---|---|---|---|"]
        for q in summary["quarters"]:
            lines.append(f"| {q['quarter']} | {q['requests']} | {q['median_decode_tps']:.1f} | {q['median_wall_decode_tps']:.1f} | {q['median_prompt_tokens']:.0f} |")
    lines += ["", "## Tasks", "", "| Task | Main passed / attempts | Control |", "|---|---|---|"]
    for task_id, row in sorted(summary["per_task"].items()):
        control = "-" if row["control"] is None else ("pass" if row["control"] else "FAIL")
        lines.append(f"| {task_id} | {row['main_passed']}/{row['main_attempts']} | {control} |")
    lines += ["", "## Conversations", "", "| Conv | Arm | Requests | Max prompt tokens |", "|---|---|---|---|"]
    for c in summary["conversations"]:
        lines.append(f"| {c['conv']} | {c['arm']} | {c['requests']} | {c['max_prompt_tokens']} |")
    if summary["compaction_events"]:
        lines += ["", "## Compactions", "", "| Seq | Reason | From -> to | Prompt tokens before | Summary chars | Fallback |", "|---|---|---|---|---|---|"]
        for c in summary["compaction_events"]:
            lines.append(f"| {c['seq']} | {c['reason']} | {c['from_conv']} -> {c['to_conv']} | {c['prompt_tokens_before']} | {c['summary_chars']} | {c['summary_fallback']} |")
    if summary["probes"]:
        lines += ["", "## Probes", "", "| Probe | Conv | Expected | Answer | Correct |", "|---|---|---|---|---|"]
        for p in summary["probes"]:
            lines.append(f"| {p['probe']} | {p['conv']} | {p['expected'][0]} | {p['answer'][:60].replace('|', '/').replace(chr(10), ' ')} | {'truncated' if p.get('truncated') else p['correct']} |")
    if summary["vram"]:
        lines += ["", f"## Memory (warm-up ends at seq {summary['warmup_end_seq']})", "",
                  "| GPU | After first turn MiB | After warm-up (baseline) | Min | Max | Max deviation % |", "|---|---|---|---|---|---|"]
        for r in summary["vram"]:
            ft = "-" if r["first_turn_mib"] is None else f"{r['first_turn_mib']:.0f}"
            lines.append(f"| {r['gpu']} | {ft} | {r['baseline_mib']:.0f} | {r['min_mib']:.0f} | {r['max_mib']:.0f} | {r['max_dev_pct']} |")
        if summary["rss"]:
            lines += ["", "Server memory (MiB): " + ", ".join(f"{k} {v:.0f}" for k, v in summary["rss"].items() if v is not None)]
    lines += ["", "## Thresholds", "", "```", json.dumps(summary["thresholds"], indent=2), "```", ""]
    write_text(os.path.join(out_dir, f"report{suffix}.md"), "\n".join(lines))


def print_verdicts(summary):
    print(f"\n=== soak verdicts: {summary['overall']} ===")
    for note in summary.get("notes", []):
        print(f"  note: {note}")
    for v in summary["verdicts"]:
        print(f"  {v['status']:<8} {v['name']:<24} {v['value']}  (threshold {v['threshold']})")
    t = summary["totals"]
    rate = f"{t['main_pass_rate']:.1%}" if t["main_pass_rate"] is not None else "n/a"
    ms = summary.get("mode_switches") or {}
    if ms.get("count"):
        print(f"  thinking-mode switches (not gated): {ms['count']}, TTFT median {ms['median_ttft_ms']} ms, max {ms['max_ttft_ms']} ms", flush=True)
    print(f"  main-arm pass rate {rate} of {t['main_attempts']}; control {t['control_passed']}/{t['control_run']}; "
          f"{t['requests']} requests, {t['compactions']} compactions, {t['elapsed_h']} h", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------------------------------

def compaction_reserve_for(cfg):
    probe, floor = cfg["probe_max_tokens"], min(1024, cfg["probe_max_tokens"])
    return (probe + PROBE_QUESTION_TOKENS) + 2 * (floor + PROBE_QUESTION_TOKENS) + cfg["summary_max_tokens"] + PROBE_QUESTION_TOKENS


def check_config(cfg):
    """Refuses (exit 2) a configuration that cannot run: a reply floor outside 1..max_tokens, a spiral limit under 1, or a
    compaction trigger with no room for a task after the system prompt and the tools."""
    problems = []
    if not 1 <= cfg["min_task_reply"] <= cfg["max_tokens"]:
        problems.append(f"--min-task-reply {cfg['min_task_reply']} must be between 1 and --max-tokens {cfg['max_tokens']}")
    if cfg["spiral_turns"] < 1:
        problems.append(f"--spiral-turns {cfg['spiral_turns']} must be at least 1")
    reserve = compaction_reserve_for(cfg)
    trigger = min(cfg["compact_at"] * cfg["context_limit"], cfg["context_limit"] - cfg["min_task_reply"] - reserve)
    floor = est_tokens(TOOLS, cfg["chars_per_token"]) + est_tokens(SYSTEM_PROMPT, cfg["chars_per_token"]) + 4096
    if trigger < floor:
        problems.append(f"the compaction trigger would be {trigger:.0f} tokens (context {cfg['context_limit']} - min task reply "
                        f"{cfg['min_task_reply']} - end-of-conversation reserve {reserve}), under the {floor} a conversation needs "
                        "for the system prompt, the tools and one task; raise --context-limit or lower the budgets")
    if problems:
        print("refused: " + "; ".join(problems), flush=True)
        sys.exit(2)
    print(f"compaction trigger {trigger:.0f} of {cfg['context_limit']} tokens ({trigger / cfg['context_limit']:.0%}); "
          f"task replies {cfg['min_task_reply']}-{cfg['max_tokens']}, end-of-conversation reserve {reserve}", flush=True)


def precheck_server(cfg):
    """Refuses a soak whose --context-limit is more than the server reserves (vram.textContextTokens): every compaction
    would then be planned past the caches. A server that does not report the knob only gets a warning."""
    url = cfg["base_url"].rstrip("/") + "/settings/engine/vram.textContextTokens"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            reserved = json.loads(resp.read().decode("utf-8")).get("value")
    except (OSError, ValueError, AttributeError) as error:
        print(f"warning: could not read the server's reserved context ({error}); make sure --context-limit matches vram.textContextTokens", flush=True)
        return
    if not isinstance(reserved, int) or reserved <= 0:
        print(f"warning: the server reports vram.textContextTokens={reserved!r} (planned from the first request); set it to "
              f"{cfg['context_limit']} in settings.json so the reservation is fixed", flush=True)
        return
    if cfg["context_limit"] > reserved:
        print(f"refused: --context-limit {cfg['context_limit']} exceeds the server's reserved context {reserved} "
              "(vram.textContextTokens); lower it or raise the knob", flush=True)
        sys.exit(2)
    print(f"server reserves {reserved} tokens of context; --context-limit {cfg['context_limit']}", flush=True)


def precheck_sampler(cfg):
    """A sampler that cannot read the GPUs or the server would only report NO DATA after hours: refuse to start instead."""
    if cfg["sample_source"] != "system":
        return
    first = sample_system(cfg.get("server_pid"))
    if not first.get("gpus"):
        raise SystemExit("sampler: nvidia-smi gave no GPU reading (--sample-source mock is for the self-test only)")
    if cfg.get("server_pid") and first.get("rss_mib") is None:
        raise SystemExit(f"sampler: no VmRSS in /proc/{cfg['server_pid']}/status; is --server-pid the server's own process?")
    if not cfg.get("server_pid"):
        print("warning: no --server-pid, so the rss_growth verdict will read NO DATA", flush=True)
    print("sampler: " + ", ".join(f"gpu{g['index']} {g['mem_used_mib']:.0f} MiB" for g in first["gpus"])
          + (f", server VmRSS {first['rss_mib']:.0f} MiB" if first.get("rss_mib") is not None else ""), flush=True)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", help="output directory (events.jsonl, samples.jsonl, state.json, workspace/, report)")
    p.add_argument("--rescore", metavar="EVENTS_JSONL",
                   help="recompute every verdict offline from an existing events.jsonl (samples.jsonl beside it); writes "
                        "summary-rescored.json and report-rescored.md to --out, or beside the file")
    p.add_argument("--base-url", default="http://127.0.0.1:5077")
    p.add_argument("--model", help="the model string the server resolves (the GGUF path for the HartsyInference API)")
    p.add_argument("--context-limit", type=int, default=32768, help="the server's reserved context (vram.textContextTokens)")
    p.add_argument("--compact-at", type=float, default=0.9, help="compact at most at this share of the context; with the default budgets at 32,768 the reply floor and the reserve set a lower trigger, so this only binds at larger contexts")
    p.add_argument("--max-tokens", type=int, default=12288,
                   help="largest max_tokens of a task turn (a long write_file call plus its reasoning needs room)")
    p.add_argument("--min-task-reply", type=int, default=8192,
                   help="a task turn always gets at least this much reply room; the compaction trigger keeps it free")
    p.add_argument("--spiral-turns", type=int, default=3,
                   help="stop a task as failed after this many task turns in a row ran out of max_tokens mid-call")
    p.add_argument("--chars-per-token", type=float, default=3.0, help="estimate for text not yet counted by the server")
    p.add_argument("--max-hours", type=float, default=3.0)
    p.add_argument("--max-turns", type=int, default=0, help="stop after this many requests (0: no limit)")
    p.add_argument("--max-rounds", type=int, default=0, help="stop after this many rounds of the main task list (0: no limit)")
    p.add_argument("--tasks", help="comma-separated task ids for the main arm (default: all coding tasks)")
    p.add_argument("--control-tasks", help="comma-separated control task ids (default: the last four coding tasks)")
    p.add_argument("--no-control", action="store_true")
    p.add_argument("--recall-after", type=int, default=3, help="ask the ticket probe after this many tasks of a conversation (0: never)")
    p.add_argument("--task-max-requests", type=int, default=40)
    p.add_argument("--task-max-compactions", type=int, default=2)
    p.add_argument("--task-max-failures", type=int, default=2)
    p.add_argument("--request-timeout", type=float, default=1800.0)
    p.add_argument("--stall-timeout", type=float, default=900.0,
                   help="no bytes for this long is a timeout (until the first answer, --request-timeout applies: a cold load is silent)")
    p.add_argument("--max-consecutive-errors", type=int, default=10, help="stop with exit 4 after this many unanswered requests in a row")
    p.add_argument("--probe-thinking", choices=["same", "off"], default="same",
                   help="thinking mode of the probes, the needle and the summary: 'same' as the task turns (default; a switch "
                        "inside a conversation changes the Qwen4 prompt's first line and costs a full re-prefill) or 'off'")
    p.add_argument("--probe-max-tokens", type=int, default=None,
                   help="max_tokens of a recall probe or the needle (default 3072 with thinking, 256 with --probe-thinking off)")
    p.add_argument("--summary-max-tokens", type=int, default=None,
                   help="max_tokens of the compaction summary (default 3072 with thinking, 2048 with --probe-thinking off)")
    p.add_argument("--compact-every", type=int, default=0,
                   help="also compact a main-arm conversation after this many requests (0: only by size); for the dry run")
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--retry-wait", type=float, default=10.0)
    p.add_argument("--test-timeout", type=float, default=120.0)
    p.add_argument("--python-timeout", type=float, default=30.0)
    p.add_argument("--drop-reasoning", action="store_true", help="do not send reasoning_content back (default: echo it, as Qwen4 keeps it)")
    p.add_argument("--seed", type=int, default=1, help="codename seed")
    p.add_argument("--server-pid", type=int, help="server process id for VmRSS/RssAnon from /proc")
    p.add_argument("--sample-interval", type=float, default=10.0)
    p.add_argument("--sample-source", choices=["system", "mock"], default="system", help="mock reads <base-url>/mock/system (self-test only)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-only", action="store_true")
    for key, value in DEFAULT_THRESHOLDS.items():
        p.add_argument("--t-" + key.replace("_", "-"), type=type(value), default=value, dest="t_" + key)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.rescore:
        events_path = os.path.abspath(args.rescore)
        target = os.path.abspath(args.out or os.path.dirname(events_path))
        os.makedirs(target, exist_ok=True)
        overrides = {k: getattr(args, "t_" + k) for k in DEFAULT_THRESHOLDS if getattr(args, "t_" + k) != DEFAULT_THRESHOLDS[k]}
        summary = build_summary(target, events_path, overrides)
        print("thresholds used: " + ", ".join(f"{k}={v}" for k, v in summary["thresholds"].items())
              + (f"\n  (overridden on the command line: {', '.join(sorted(overrides))})" if overrides else ""), flush=True)
        write_report(summary, target, suffix="-rescored")
        print_verdicts(summary)
        previous = os.path.join(os.path.dirname(events_path), "summary.json")
        if os.path.exists(previous):
            before = {v["name"]: v for v in json.loads(read_text(previous)).get("verdicts", [])}
            print("\n=== verdicts: the run's own summary vs rescored ===")
            names = list(dict.fromkeys([v["name"] for v in summary["verdicts"]] + list(before)))
            now = {v["name"]: v for v in summary["verdicts"]}
            for name in names:
                b, a = before.get(name), now.get(name)
                print(f"  {name:<24} {(b or {}).get('status', '-'):<8} -> {(a or {}).get('status', '-'):<8} {(a or {}).get('value', '')}")
        print(f"rescored {events_path}: {target}/summary-rescored.json, report-rescored.md", flush=True)
        return 0 if summary["overall"] == "PASS" else 1
    if not args.out:
        raise SystemExit("--out is required")
    out = os.path.abspath(args.out)
    if args.report_only:
        summary = build_summary(out)
        write_report(summary, out)
        print_verdicts(summary)
        return 0 if summary["overall"] == "PASS" else 1
    coding, probes = load_suite()
    ids = [t["id"] for t in coding]
    state_path = os.path.join(out, "state.json")
    if args.resume:
        if not os.path.exists(state_path):
            raise SystemExit(f"--resume: {state_path} does not exist")
        cfg = json.loads(read_text(os.path.join(out, "config.json")))
        cfg["out"] = out
        defaults = parse_args(["--out", "x"]).__dict__
        # A resumed run may extend its budget or follow a server restarted elsewhere.
        for key in ("max_hours", "max_turns", "max_rounds", "base_url", "model"):
            if getattr(args, key) != defaults[key]:
                cfg[key] = getattr(args, key)
    else:
        if os.path.exists(state_path):
            raise SystemExit(f"{out} already holds a run; use --resume or a new --out")
        if not args.model:
            raise SystemExit("--model is required")
        main_tasks = args.tasks.split(",") if args.tasks else ids
        control = [] if args.no_control else (args.control_tasks.split(",") if args.control_tasks else ids[-4:])
        for t in main_tasks + control:
            if t not in ids:
                raise SystemExit(f"unknown task {t!r}; known: {', '.join(ids)}")
        cfg = {"out": out, "base_url": args.base_url, "model": args.model, "context_limit": args.context_limit,
               "compact_at": args.compact_at, "max_tokens": args.max_tokens, "min_task_reply": args.min_task_reply,
               "spiral_turns": args.spiral_turns, "chars_per_token": args.chars_per_token,
               "max_hours": args.max_hours, "max_turns": args.max_turns, "max_rounds": args.max_rounds, "main_tasks": main_tasks,
               "control_tasks": control, "recall_after": args.recall_after, "task_max_requests": args.task_max_requests,
               "task_max_compactions": args.task_max_compactions, "task_max_failures": args.task_max_failures,
               "request_timeout": args.request_timeout, "stall_timeout": args.stall_timeout, "retries": args.retries,
               "retry_wait": args.retry_wait, "test_timeout": args.test_timeout, "python_timeout": args.python_timeout,
               "drop_reasoning": args.drop_reasoning, "max_consecutive_errors": args.max_consecutive_errors,
               "probe_max_tokens": args.probe_max_tokens or (256 if args.probe_thinking == "off" else 3072),
               "summary_max_tokens": args.summary_max_tokens or (2048 if args.probe_thinking == "off" else 3072),
               "probe_thinking": args.probe_thinking, "compact_every": args.compact_every, "seed": args.seed, "server_pid": args.server_pid,
               "sample_interval": args.sample_interval, "sample_source": args.sample_source,
               "thresholds": {k: getattr(args, "t_" + k) for k in DEFAULT_THRESHOLDS}}
        check_config(cfg)
        precheck_server(cfg)
        precheck_sampler(cfg)
        os.makedirs(out, exist_ok=True)
        write_text(os.path.join(out, "config.json"), json.dumps({k: v for k, v in cfg.items() if k != "out"}, indent=2))
    if args.server_pid:
        cfg["server_pid"] = args.server_pid
    if args.resume:
        precheck_server(cfg)
        precheck_sampler(cfg)
    session = Session(cfg, (coding, probes))
    if args.resume:
        session.load_state()
    else:
        session.init_state()
    print(f"soak: {cfg['base_url']} model {cfg['model']} context {cfg['context_limit']}; out {out}", flush=True)
    session.sampler = Sampler(os.path.join(out, "samples.jsonl"), cfg["sample_interval"], cfg.get("server_pid"),
                              cfg["base_url"] if cfg["sample_source"] == "mock" else None, lambda: session.seq)
    session.sampler.sample_now()
    session.sampler.start()

    def on_term(signum, frame):
        raise StopRun(f"signal {signum}")
    signal.signal(signal.SIGINT, on_term)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, on_term)
    code = 0
    try:
        session.run()
    except StopRun as stop:
        # No save here: the last checkpoint is consistent (it never holds a tool call without its result); records
        # written after it are dropped and redone by --resume.
        print(f"soak stopped ({stop}); checkpoint kept, continue with --resume", flush=True)
        code = 3
    except WireError as error:
        print(f"soak aborted: {error}", flush=True)
        code = 2
    except ServerDied as error:
        print(f"soak stopped, server died: {error}; checkpoint kept, --resume once the server is back", flush=True)
        code = 4
    finally:
        session.sampler.stop_event.set()
        session.sampler.join(timeout=30)
    summary = build_summary(out)
    write_report(summary, out)
    print_verdicts(summary)
    if code:
        return code
    return 0 if summary["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
