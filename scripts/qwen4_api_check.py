"""End-to-end checks of the HartsyInference API serving Qwen4-35B-A3B, for the api stage of scripts/qwen4_pod_run.sh.

    python3 scripts/qwen4_api_check.py --server http://127.0.0.1:5077 --model /path/to/Qwen4-...-00001-of-00003.gguf --out api.json
                                       [--soak 20] [--max-growth-mib 512] [--long 8000,32000] [--gpu 0]

The server must already be running. Each check runs even when an earlier one failed; every result goes to --out, and the exit
code is 1 when any check failed. Checks:

  health         GET /health answers 200
  capital        thinking off, non-streaming: the reply names Canberra; usage and timings are present, decode rate above zero
  thinking       thinking on: a reasoning_content or a reply comes back (the reasoning is recorded, not judged)
  effort         reasoning_effort "low" is accepted
  stream         stream true: at least two content deltas, a final [DONE], the deltas join to a non-empty reply
  concurrent     two requests at once both answer 200 (the server queues them; the default concurrency is 1)
  image          an image part on this text route is refused with a 4xx, or the 501 the API gives a feature not built yet, and a
                 message that names images; a 500 or any other answer fails
  long-<n>       a prompt of about n tokens with a code word at its start: the reply holds the code word; prefill rate recorded
  soak           --soak short requests one after another: device memory after the last stays within --max-growth-mib of
                 the reading after the second (nvidia-smi: every GPU together, or the one --gpu names)

Stdlib only.
"""
import argparse
import base64
import json
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib


def pixel_png():
    """A valid 1x1 RGB PNG (mid grey), base64: enough for the server to see an image part."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"\x00\x80\x80\x80")) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def request(server, path, body=None, timeout=3600):
    """Returns (status, parsed JSON or text, seconds)."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(server.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            status = response.status
    except urllib.error.HTTPError as ex:
        raw = ex.read().decode("utf-8", errors="replace")
        status = ex.code
    elapsed = time.time() - started
    try:
        return status, json.loads(raw), elapsed
    except ValueError:
        return status, raw, elapsed


def chat_body(model, content, max_tokens, thinking, **extra):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": thinking}}
    body.update(extra)
    return body


def message(reply):
    try:
        return reply["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return {}


def vram_mib(gpu):
    """Used device memory in MiB: of every GPU together for "all" (a split model spans them), else of the GPU at that index."""
    select = [] if gpu == "all" else ["-i", str(gpu)]
    try:
        out = subprocess.run(["nvidia-smi", *select, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return sum(int(line) for line in out.splitlines()) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Checks:
    def __init__(self):
        self.results = []

    def record(self, name, ok, **details):
        self.results.append({"check": name, "ok": bool(ok), **details})
        print(f"{'PASS' if ok else 'FAIL'} {name}: {json.dumps(details)[:400]}", flush=True)

    def guarded(self, name, fn):
        try:
            fn()
        except Exception as ex:   # a check that throws is a failed check, and the others still run
            self.record(name, False, error=f"{type(ex).__name__}: {ex}")


def check_capital(c, server, model):
    status, reply, secs = request(server, "/v1/chat/completions",
                                  chat_body(model, "What is the capital city of Australia? Answer in one word.", 32, False))
    text = message(reply).get("content") or ""
    timings = reply.get("timings") if isinstance(reply, dict) else None
    usage = reply.get("usage") if isinstance(reply, dict) else None
    ok = (status == 200 and "canberra" in text.lower() and usage and usage.get("completion_tokens", 0) >= 1
          and timings and timings.get("predicted_per_second", 0) > 0)
    c.record("capital", ok, status=status, seconds=round(secs, 2), content=text[:200], usage=usage, timings=timings)


def check_thinking(c, server, model):
    status, reply, secs = request(server, "/v1/chat/completions", chat_body(
        model, "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?", 768, True))
    msg = message(reply)
    reasoning, content = msg.get("reasoning_content") or "", msg.get("content") or ""
    finish = reply["choices"][0].get("finish_reason") if isinstance(reply, dict) and reply.get("choices") else None
    c.record("thinking", status == 200 and (reasoning or content), status=status, seconds=round(secs, 2), finish_reason=finish,
             reasoning_chars=len(reasoning), reasoning_head=reasoning[:300], content=content[:300],
             mentions_five_cents=("0.05" in content or "5 cents" in content.lower() or "five cents" in content.lower()))


def check_effort(c, server, model):
    status, reply, secs = request(server, "/v1/chat/completions", chat_body(
        model, "Is 91 a prime number? Answer yes or no, then one reason.", 512, True, reasoning_effort="low"))
    msg = message(reply)
    c.record("effort", status == 200 and bool((msg.get("content") or "") + (msg.get("reasoning_content") or "")), status=status,
             seconds=round(secs, 2), reasoning_chars=len(msg.get("reasoning_content") or ""), content=(msg.get("content") or "")[:200],
             error=None if status == 200 else str(reply)[:300])


def check_stream(c, server, model):
    body = chat_body(model, "Count from one to five in words, separated by commas.", 48, False, stream=True,
                     stream_options={"include_usage": True})
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    deltas, done, usage, first_at = [], False, None, None
    started = time.time()
    with urllib.request.urlopen(req, timeout=3600) as response:
        status = response.status
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            event = json.loads(payload)
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    first_at = first_at or time.time() - started
                    deltas.append(piece)
    text = "".join(deltas)
    c.record("stream", status == 200 and done and len(deltas) >= 2 and text.strip(), status=status, deltas=len(deltas), done=done,
             first_piece_s=None if first_at is None else round(first_at, 2), seconds=round(time.time() - started, 2),
             content=text[:200], usage=usage)


def check_concurrent(c, server, model):
    outcomes = [None, None]

    def one(i):
        outcomes[i] = request(server, "/v1/chat/completions",
                              chat_body(model, f"Name {('a fruit', 'a river')[i]}. One word only.", 16, False))

    threads = [threading.Thread(target=one, args=(i,)) for i in range(2)]
    started = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    statuses = [o[0] if o else None for o in outcomes]
    contents = [(message(o[1]).get("content") or "")[:80] if o else None for o in outcomes]
    c.record("concurrent", statuses == [200, 200] and all(contents), statuses=statuses, contents=contents,
             seconds=round(time.time() - started, 2), each_s=[round(o[2], 2) if o else None for o in outcomes])


def check_image(c, server, model):
    # A text-only model refuses the image part (4xx, or the 501 for a feature not built). A model with a vision tower answers about it:
    # the image is one grey pixel, so the answer names the colour.
    body = {"model": model, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What colour is this image? Answer in one word."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + pixel_png()}}]}]}
    status, reply, secs = request(server, "/v1/chat/completions", body)
    text = (message(reply).get("content") or "").lower()
    refused = (400 <= status < 500 or status == 501) and "image" in str(reply).lower()
    sees = status == 200 and ("gray" in text or "grey" in text)
    c.record("image", refused or sees, status=status, seconds=round(secs, 2), content=text[:120], reply=str(reply)[:200])


def check_long(c, server, model, tokens):
    # About 15 tokens per filler sentence; the reported prompt_tokens is the real count.
    filler = " ".join(f"Note {i}: the weather station in district {i} reported light wind and a clear sky." for i in range(max(1, tokens // 15)))
    prompt = ("Remember this: the secret code word is PELICAN-42.\n\n" + filler +
              "\n\nWhat is the secret code word given at the very start? Reply with the code word only.")
    status, reply, secs = request(server, "/v1/chat/completions", chat_body(model, prompt, 24, False))
    text = message(reply).get("content") or ""
    timings = reply.get("timings") if isinstance(reply, dict) else None
    usage = reply.get("usage") if isinstance(reply, dict) else None
    c.record(f"long-{tokens}", status == 200 and "pelican" in text.lower(), status=status, seconds=round(secs, 2), content=text[:120],
             prompt_tokens=(usage or {}).get("prompt_tokens"), prompt_ms=(timings or {}).get("prompt_ms"),
             prompt_per_second=(timings or {}).get("prompt_per_second"), error=None if status == 200 else str(reply)[:300])


def check_soak(c, server, model, count, max_growth, gpu):
    readings, failures = [], 0
    for i in range(count):
        status, _, _ = request(server, "/v1/chat/completions",
                               chat_body(model, f"Write one short sentence about the number {i + 1}.", 48, False))
        failures += status != 200
        readings.append(vram_mib(gpu))
    base = readings[1] if len(readings) > 1 else readings[0]
    growth = None if base is None or readings[-1] is None else readings[-1] - base
    ok = failures == 0 and (growth is None or growth <= max_growth)
    c.record("soak", ok, requests=count, failures=failures, vram_mib=readings, growth_mib=growth, max_growth_mib=max_growth,
             note=None if growth is not None else "nvidia-smi gave no reading; growth not checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:5077")
    parser.add_argument("--model", required=True, help="the model as the API resolves it: an id or the GGUF path")
    parser.add_argument("--out", required=True)
    parser.add_argument("--soak", type=int, default=20)
    parser.add_argument("--max-growth-mib", type=int, default=512)
    parser.add_argument("--long", default="8000", help="comma-separated prompt sizes in tokens; empty skips")
    parser.add_argument("--gpu", default="all", help="GPU index whose memory the soak reads, or all (default)")
    args = parser.parse_args()

    c = Checks()
    c.guarded("health", lambda: c.record("health", request(args.server, "/health")[0] == 200))
    c.guarded("capital", lambda: check_capital(c, args.server, args.model))
    c.guarded("thinking", lambda: check_thinking(c, args.server, args.model))
    c.guarded("effort", lambda: check_effort(c, args.server, args.model))
    c.guarded("stream", lambda: check_stream(c, args.server, args.model))
    c.guarded("concurrent", lambda: check_concurrent(c, args.server, args.model))
    c.guarded("image", lambda: check_image(c, args.server, args.model))
    for size in [int(s) for s in args.long.split(",") if s.strip()]:
        c.guarded(f"long-{size}", lambda size=size: check_long(c, args.server, args.model, size))
    if args.soak > 0:
        c.guarded("soak", lambda: check_soak(c, args.server, args.model, args.soak, args.max_growth_mib, args.gpu))

    failed = [r["check"] for r in c.results if not r["ok"]]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"server": args.server, "model": args.model, "failed": failed, "results": c.results}, f, indent=2)
    print(f"{len(c.results) - len(failed)}/{len(c.results)} API checks passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
