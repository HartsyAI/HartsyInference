#!/usr/bin/env python3
"""A scripted stand-in for the HartsyInference API, for testing long_session.py without a model.

It serves POST /v1/chat/completions as a stream with the frames ChatStreamTranslator.cs writes (role frame, a
`hartsy.status` event, reasoning and content deltas, tool calls both as fragments and whole, a finish frame with
`timings`, a usage frame with `prompt_tokens_details.cached_tokens`, then `[DONE]`), GET /health, and GET /mock/system
(fake GPU and RSS readings for the sampler). Its "model" solves each task by applying the task's reference solution
through tool calls, answers compaction requests with a summary and answers the recall probes from the conversation.
It keeps one retained conversation, like the engine, so cached_tokens is the common prefix with the previous request.

Faults (each can be combined; N is --fault-after):
  wrong_late       after a compaction, the control tasks are "finished" without writing the solution
  slow_decode      predicted_per_second drops to 60% from request N on
  cache_miss       no retained conversation: cached_tokens is always 0
  slow_ttft        prompt_ms is 4500 ms on every request
  bad_tool_json    from request N on, the next three tool calls carry arguments that are not valid JSON
  loop_reply       from request N on, final answers end in a repetition loop
  refusal          request N answers 503 before streaming; request N+3 fails mid-stream with an error frame
  slow_turn        request N sends nothing for --slow-seconds
  vram_growth      GPU 0 memory grows 1% every 4 requests from request N on
  rss_growth       server RSS grows 100 MiB per request from request N on
  wrong_recall     recall and needle probes are answered wrongly
  dropped_call     from request N on, the next two tool calls come back as call markup in the content with no call
                   (what the engine shows when its parser drops a malformed call)
  server_dies      from request N on, every request is dropped without an answer
  no_usage         no usage frame (the wire check must abort the run)
  warmup_growth    GPU 0 memory and RSS grow during the first 30 requests, then stay flat (must not fail)
  memory_plateau   the S3 shape: RssAnon climbs for the first 24 requests then oscillates +-150 MiB; GPU 1 steps up three
                   times (allocator high-water) then stays flat. Must PASS rss_growth and vram_flat
  rss_leak         RssAnon grows 20 MiB per request (1.2 GB per simulated hour) all session: must FAIL
  rss_slow_leak    RssAnon grows 3 MiB per request (180 MiB/h): too slow to move the quarter medians past 512 MiB, but the
                   slope must FAIL
  vram_leak        GPU 1 grows 8 MiB per request (480 MiB/h): must FAIL
  truncated_call   at request N and N+15, a task turn runs out of max_tokens mid-call: the first with empty content (the
                   engine drops the call), the second with the unclosed call text as content (the engine's coming fix)
  spiral           from request N on, every task turn of the task in progress runs out of max_tokens mid-call
  truncate_probes  probe and needle replies run out of max_tokens inside their reasoning (finish length, no answer):
                   they must be flagged probe_truncated, not scored as wrong

    python3 mock_server.py --port 8099 [--fault NAME ...] [--fault-after N]
"""
import argparse
import json
import math
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import long_session as ls  # noqa: E402

CONTROL_IDS = None   # the control tasks, filled from the suite (the last four coding tasks)


def render_message(m):
    parts = [f"<|{m.get('role')}|>", m.get("content") or "", m.get("reasoning_content") or ""]
    for call in m.get("tool_calls") or []:
        parts.append(f"<call {call.get('id')} {call['function']['name']}>{call['function']['arguments']}</call>")
    if m.get("tool_call_id"):
        parts.append(f"<for {m['tool_call_id']}>")
    return "".join(parts) + "<|end|>"


def render(messages, tools, thinking=True):
    """The prompt text. Like the Qwen4 template (Qwen4ChatEncoder), it starts with the reasoning mode, so a request that
    switches thinking on or off shares no prefix with the conversation the server retained."""
    mode = "high" if thinking else "off"
    return f"Reasoning effort is set to {mode}." + json.dumps(tools, sort_keys=True) + "".join(render_message(m) for m in messages)


class MockModel:
    def __init__(self, faults=(), fault_after=40, slow_seconds=5.0, stop_file=None, stop_at=0, context_limit=0, reserve=None):
        self.context_limit = context_limit
        self.reserve = context_limit if reserve is None else reserve   # what /settings/engine/vram.textContextTokens reports
        self.dropped_left = 2
        self.spiral_folder = None
        self.cuts_done = []
        global CONTROL_IDS
        self.coding, _ = ls.load_suite()
        self.by_id = {t["id"]: t for t in self.coding}
        CONTROL_IDS = {t["id"] for t in self.coding[-4:]}
        self.faults = set(faults)
        self.fault_after = fault_after
        self.slow_seconds = slow_seconds
        self.stop_file, self.stop_at = stop_file, stop_at
        self.retained = ""
        self.requests = 0
        self.bad_json_left = 3
        self.lock = threading.Lock()

    # --- the scripted "model" -----------------------------------------------------------------------------------------

    def plan(self, task, folder, sabotage):
        seed = os.path.join(task["dir"], "seed")
        first = sorted(os.path.relpath(os.path.join(d, f), seed).replace(os.sep, "/")
                       for d, _, files in os.walk(seed) for f in files if f.endswith(".py") and f != "__init__.py")[0]
        steps = [("list_dir", {"path": folder}), ("read_file", {"path": f"{folder}/{first}"})]
        if not sabotage:
            solution = os.path.join(task["dir"], "solution")
            if os.path.isdir(solution):
                for d, _, files in sorted(os.walk(solution)):
                    for name in sorted(files):
                        rel = os.path.relpath(os.path.join(d, name), solution).replace(os.sep, "/")
                        steps.append(("write_file", {"path": f"{folder}/{rel}", "content": ls.read_text(os.path.join(d, name))}))
            for edit in task.get("solution_edits", []):
                steps.append(("edit_file", {"path": f"{folder}/{edit['path']}", "old_text": edit["old"], "new_text": edit["new"]}))
        steps.append(("run_tests", {"path": folder}))
        return steps

    def decide(self, messages):
        """Returns (reasoning, content, [(name, arguments text)])."""
        users = [i for i, m in enumerate(messages) if m["role"] == "user"]
        last = messages[users[-1]]["content"] if users else ""
        wrong = "wrong_recall" in self.faults
        if last.startswith("The conversation is getting long"):
            seen = []
            for m in messages:
                if m["role"] == "user":
                    for folder, ticket in re.findall(r"Ticket: (\S+)\nProject folder: `([^`]+)/`", m["content"]):
                        seen.append(f"- `{ticket}` ticket {folder}: done, tests passed")
            return "Summarizing.", "State summary:\n" + "\n".join(seen), []
        if "what sprint codename" in last:
            first = next(m["content"] for m in messages if m["role"] == "user")
            name = re.search(r"Sprint codename: (\S+)", first).group(1)
            return "It was in the first message.", ("no idea" if wrong else name), []
        if "ticket ID of the task" in last:
            folder = re.search(r"project folder `([^`]+)/`", last).group(1)
            for m in messages:
                if m["role"] == "user" and f"Project folder: `{folder}/`" in m["content"]:
                    ticket = re.search(r"Ticket: (\S+)", m["content"]).group(1)
                    return "Looking back.", ("ABC-0000" if wrong else ticket), []
            return "Not found.", "I do not know.", []
        if "leftover cents" in last and last.startswith("Quick check"):
            folder = re.search(r"project folder `([^`]+)/`", last).group(1)
            for m in messages:
                for call in m.get("tool_calls") or []:
                    args = call["function"]["arguments"]
                    if f"{folder}/DECISIONS.md" in args:
                        choice = re.search(r"leftover: (first|last)", json.loads(args)["content"]).group(1)
                        if wrong:
                            choice = "last" if choice == "first" else "first"
                        return "I wrote it down.", choice.capitalize() + ".", []
            return "Not found.", "I do not remember.", []
        at = max(i for i in users if "Project folder: `" in messages[i]["content"])
        folder = re.findall(r"Project folder: `([^`]+)/`", messages[at]["content"])[-1]
        task = self.by_id[folder.split("-", 1)[1]]
        sabotage = ("wrong_late" in self.faults and task["id"] in CONTROL_IDS
                    and any(m["role"] == "user" and m["content"].startswith("Summary of the work so far") for m in messages))
        steps = self.plan(task, folder, sabotage)
        later = messages[at + 1:]
        done = sum(1 for i, m in enumerate(later) if m["role"] == "assistant" and not (
            i + 1 < len(later) and later[i + 1]["role"] == "user" and later[i + 1]["content"].startswith("Your last reply ran out of tokens")))
        if done < len(steps):
            name, args = steps[done]
            return f"Step {done + 1}: {name} in {folder}.", "", [(name, json.dumps(args))]
        content = f"Done with {task['ticket']}: the change is in `{folder}/` and its tests pass."
        if "loop_reply" in self.faults and self.requests >= self.fault_after:
            content += " " + "the fix is in place " * 40
        return "All steps are done.", content, []

    # --- one request --------------------------------------------------------------------------------------------------

    def respond(self, body):
        """Returns (kind, payload): ("error", (status, json)), ("sleep", seconds) or ("stream", frames)."""
        with self.lock:
            self.requests += 1
            n = self.requests
            if self.stop_file and self.stop_at and n == self.stop_at:
                ls.write_text(self.stop_file, "stop")
            if "refusal" in self.faults and n == self.fault_after:
                return "error", (503, {"error": {"message": "injected refusal: the server is busy", "type": "server_error"}})
            if "slow_turn" in self.faults and n == self.fault_after:
                return "sleep", self.slow_seconds
            if "server_dies" in self.faults and n >= self.fault_after:
                return "drop", None
            messages, tools = body["messages"], body.get("tools") or []
            # Refusals the engine makes: tool-call arguments in the history that are not a JSON object (the Qwen4 encoder
            # throws), and a prompt plus max_tokens past the reserved context.
            for m in messages:
                for call in m.get("tool_calls") or []:
                    try:
                        ok = isinstance(json.loads(call["function"]["arguments"] or "{}"), dict)
                    except ValueError:
                        ok = False
                    if not ok:
                        return "error", (400, {"error": {"message": f"Qwen4 tool call '{call['function']['name']}' has arguments that are not valid JSON",
                                                         "type": "invalid_request_error"}})
            thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking") is not False
            prompt_tokens = len(render(messages, tools, thinking) + "<|assistant|>") // 4 + 1
            if self.context_limit and prompt_tokens + (body.get("max_tokens") or 0) > self.context_limit:
                return "error", (400, {"error": {"message": f"prompt {prompt_tokens} + max_tokens {body.get('max_tokens')} exceeds the reserved context {self.context_limit}",
                                                 "type": "invalid_request_error"}})
            reasoning, content, calls = self.decide(messages)
            last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            truncated = "truncate_probes" in self.faults and last_user.startswith("Quick check")
            folder = (re.findall(r"Project folder: `([^`]+)/`", "".join(m["content"] for m in messages if m["role"] == "user")) or [None])[-1]
            cut_call = False
            if not truncated and calls and not last_user.startswith("Quick check"):
                due = [mark for mark in (self.fault_after, self.fault_after + 15) if n >= mark and mark not in self.cuts_done]
                if "truncated_call" in self.faults and due:
                    self.cuts_done.append(due[0])
                    cut_call = True
                if "spiral" in self.faults and n >= self.fault_after and self.spiral_folder in (None, folder):
                    self.spiral_folder = folder
                    cut_call = True
            if cut_call:
                name, args = calls[0]
                varied = "Planning the change: " + " ".join(t["prompt"][:120] for t in self.coding[:6])
                content = ("" if len(self.cuts_done) < 2 or "spiral" in self.faults else
                           f"<tool_call>\n<function={name}>\n<parameter=path>\n{json.loads(args).get('path', '')}\n<parameter=content>\nimport os\n")
                reasoning, calls = varied, []
            if truncated:
                reasoning, content, calls = "Going back over the earlier tasks: " + " ".join(t["prompt"][:160] for t in self.coding), "", []
            if (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False:
                reasoning = ""
            if "dropped_call" in self.faults and n >= self.fault_after and calls and self.dropped_left > 0:
                self.dropped_left -= 1
                name, args = calls[0]
                content = (f"<tool_call>\n<function={name}>\n<parameter=path>\n{json.loads(args).get('path', '')}\n"
                           "</function>\n</tool_call>")
                calls = []
            tool_calls = []
            for i, (name, args) in enumerate(calls):
                if "bad_tool_json" in self.faults and n >= self.fault_after and self.bad_json_left > 0:
                    self.bad_json_left -= 1
                    args = args[: max(1, len(args) // 2)]
                tool_calls.append({"id": f"call_{n}_{i}", "type": "function", "function": {"name": name, "arguments": args}})
            prompt_text = render(messages, tools, thinking) + "<|assistant|>"
            prompt_tokens = len(prompt_text) // 4 + 1
            if "cache_miss" in self.faults:
                cached = 0
            else:
                common = os.path.commonprefix([prompt_text, self.retained])
                cached = min(len(common) // 4, prompt_tokens - 1)
            reply = {"role": "assistant", "content": content if (content or not tool_calls) else None, "reasoning_content": reasoning}
            if tool_calls:
                reply["tool_calls"] = tool_calls
            self.retained = render(messages, tools, thinking) + render_message(reply)
            completion = (len(reasoning) + len(content) + sum(len(c["function"]["arguments"]) for c in tool_calls)) // 4 + 1
            if cut_call:
                completion = body.get("max_tokens") or completion
            evaluated = prompt_tokens - cached
            prompt_ms = 4500.0 + evaluated * 0.4 if "slow_ttft" in self.faults else 20.0 + evaluated * 0.4
            decode = 95.0 - (n % 5) * 0.3
            if "slow_decode" in self.faults and n >= self.fault_after:
                decode *= 0.6
            timings = {"prompt_n": evaluated, "prompt_ms": prompt_ms, "prompt_per_second": evaluated / prompt_ms * 1000.0,
                       "predicted_n": completion, "predicted_ms": completion / decode * 1000.0, "predicted_per_second": decode}
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion, "total_tokens": prompt_tokens + completion,
                     "prompt_tokens_details": {"cached_tokens": cached}}
            finish = "tool_calls" if tool_calls else ("length" if (truncated or cut_call) else "stop")
            if "no_usage" in self.faults:
                body = dict(body, stream_options={})
            frames = self.frames(n, body.get("model", "mock"), reasoning, content, tool_calls, finish, usage, timings,
                                 include_usage=(body.get("stream_options") or {}).get("include_usage", False),
                                 fail_midway="refusal" in self.faults and n == self.fault_after + 3)
            return "stream", frames

    def frames(self, n, model, reasoning, content, tool_calls, finish, usage, timings, include_usage, fail_midway):
        base = {"id": f"chatcmpl-mock{n}", "object": "chat.completion.chunk", "created": int(time.time()), "model": model}

        def chunk(delta, finish_reason=None, **extra):
            return "data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": finish_reason}], **extra)) + "\n\n"

        out = [chunk({"role": "assistant"}),
               "event: hartsy.status\ndata: " + json.dumps({"stage": "prefill", "done": 1, "total": 1}) + "\n\n"]
        half = len(reasoning) // 2
        for piece in (reasoning[:half], reasoning[half:]):
            if piece:
                out.append(chunk({"reasoning_content": piece}))
        if fail_midway:
            out.append("data: " + json.dumps({"error": {"message": "injected failure mid-stream", "type": "server_error"}}) + "\n\n")
            return out
        half = len(content) // 2
        for piece in (content[:half], content[half:]):
            if piece:
                out.append(chunk({"content": piece}))
        for i, call in enumerate(tool_calls):
            args = call["function"]["arguments"]
            if n % 2:   # streamed fragments: id and name first, then the argument text in pieces
                out.append(chunk({"tool_calls": [{"index": i, "id": call["id"], "type": "function", "function": {"name": call["function"]["name"], "arguments": ""}}]}))
                cut = len(args) // 2
                for piece in (args[:cut], args[cut:]):
                    out.append(chunk({"tool_calls": [{"index": i, "function": {"arguments": piece}}]}))
            else:       # a whole call in one frame
                out.append(chunk({"tool_calls": [{"index": i, "id": call["id"], "type": "function", "function": call["function"]}]}))
        out.append(chunk({}, finish, timings=timings))
        if include_usage:
            out.append("data: " + json.dumps(dict(base, choices=[], usage=usage, timings=timings)) + "\n\n")
        out.append("data: [DONE]\n\n")
        return out

    def system(self):
        n = self.requests
        jitter = ((n * 7919) % 11 - 5) / 1000.0   # +-0.5% of noise
        gpu0 = 20480.0 * (1 + jitter * 0.2)
        warm = 0.0
        if "warmup_growth" in self.faults:
            warm = min(n, 30) / 30.0      # experts loading on first use: grows, then flat
            gpu0 += 2000.0 * warm
        if "vram_growth" in self.faults and n >= self.fault_after:
            gpu0 *= 1 + 0.01 * ((n - self.fault_after) // 4 + 1)
        rss = 9000.0 + 3000.0 * warm + (100.0 * (n - self.fault_after + 1) if "rss_growth" in self.faults and n >= self.fault_after else 0.0)
        gpu1 = 10240.0 * (1 - jitter * 0.2)
        if "memory_plateau" in self.faults:
            rss += 1800.0 * min(n, 24) / 24.0 + (150.0 * math.sin(n * 2 * math.pi / 10) if n > 24 else 0.0)
            gpu1 += 140.0 * sum(1 for step in (8, 16, 22) if n >= step)
        if "rss_leak" in self.faults:
            rss += 20.0 * n
        if "rss_slow_leak" in self.faults:
            rss += 3.0 * n
        if "vram_leak" in self.faults:
            gpu1 += 8.0 * n
        return {"gpus": [{"index": 0, "mem_used_mib": round(gpu0, 1), "util_pct": 90.0, "mem_total_mib": 24564.0},
                         {"index": 1, "mem_used_mib": round(gpu1, 1), "util_pct": 60.0, "mem_total_mib": 12288.0}],
                "rss_mib": rss, "rss_anon_mib": rss - 1200.0, "host_used_mib": 40000.0, "host_avail_mib": 20000.0,
                # A simulated session clock: each request is a minute, so a 110-request self-test run spans about two hours
                # and per-hour slopes mean what they mean on the box.
                "sim_t": n * 60.0}


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send_json(self, status, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ok"})
            elif self.path == "/settings/engine/vram.textContextTokens":
                self.send_json(200, {"id": "vram.textContextTokens", "value": model.reserve})
            elif self.path == "/mock/system":
                self.send_json(200, model.system())
            else:
                self.send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            kind, payload = model.respond(body)
            try:
                if kind == "error":
                    self.send_json(*payload)
                    return
                if kind == "sleep":
                    time.sleep(payload)
                    return
                if kind == "drop":
                    self.close_connection = True
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for frame in payload:
                    self.wfile.write(frame.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return Handler


def start(port=0, **kwargs):
    """Starts a mock in a background thread; returns (server, model, base_url)."""
    model = MockModel(**kwargs)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(model))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, model, f"http://127.0.0.1:{server.server_address[1]}"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--fault", action="append", default=[])
    p.add_argument("--fault-after", type=int, default=40)
    p.add_argument("--slow-seconds", type=float, default=5.0)
    p.add_argument("--context-limit", type=int, default=0, help="refuse prompt + max_tokens above this (0: no limit)")
    args = p.parse_args()
    server, _, url = start(args.port, faults=args.fault, fault_after=args.fault_after, slow_seconds=args.slow_seconds,
                           context_limit=args.context_limit)
    print(f"mock server on {url} faults={args.fault}", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
