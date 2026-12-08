"""Next-token reference for a qwen4exp GGUF from a running llama.cpp server (llama-server), in the record format the engine's
Qwen4RealWeightsGpuTests probe writes, so compare_probe.py reads both and the probe can teacher-force this run (QWEN4_FORCE_FROM).

    python llamacpp_reference.py --server http://127.0.0.1:8080 (--text T | --ids 1,2,3 | --ids-from rec.json)
                                 [--tokens 32] [--force-from rec.json] --out ref.json

Without --force-from it asks for one greedy continuation of --tokens ids (EOS ignored) with the top-20 log-probabilities of every
step. With --force-from it scores another run's continuation instead: one single-token request per step, at the other run's
contexts. --text is tokenized by the server with special tokens parsed, so chat markers such as <|im_start|> become their ids.

The log-probabilities must be the softmax of the raw logits, not of the sampler's output: the request uses a negative temperature
(greedy, raw probabilities) and post_sampling_probs false, and the script refuses a response that looks post-sampling (top-1 at
probability 1 with nothing else). Needs a llama.cpp build whose /completion returns completion_probabilities with ids (late 2024
or newer) and that loads qwen4exp. Stdlib only.
"""
import argparse
import json
import sys
import urllib.request

TOP = 20


def post(server, path, body):
    request = urllib.request.Request(server.rstrip("/") + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.loads(response.read().decode("utf-8"))


def get(server, path):
    with urllib.request.urlopen(server.rstrip("/") + path, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def complete(server, ids, n):
    body = {
        "prompt": ids, "n_predict": n, "temperature": -1.0, "n_probs": TOP, "post_sampling_probs": False,
        "ignore_eos": True, "cache_prompt": False, "return_tokens": True,
    }
    result = post(server, "/completion", body)
    probs = result.get("completion_probabilities")
    if not probs or "top_logprobs" not in probs[0]:
        sys.exit("the server's /completion returned no completion_probabilities with top_logprobs; use a newer llama.cpp build")
    steps = []
    for entry in probs:
        top = entry["top_logprobs"]
        ids_ = [t["id"] for t in top]
        lps = [t["logprob"] for t in top]
        if len(lps) > 1 and lps[0] == 0.0 and all(v == float("-inf") or v < -60 for v in lps[1:]):
            sys.exit("the log-probabilities look post-sampling (top-1 at probability 1); this server ignores the raw-probability request")
        steps.append({"token": entry["id"], "top_ids": ids_, "top_logprobs": lps})
    return steps


def read_ids(path, key):
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    return record[key] if key in record else None, record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text")
    source.add_argument("--ids")
    source.add_argument("--ids-from")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--force-from")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    forced = None
    if args.force_from:
        prompt, record = read_ids(args.force_from, "prompt_ids")
        forced = record.get("fed_ids") or record.get("decoded_ids")
        if not prompt or not forced:
            sys.exit(f"{args.force_from} has no prompt_ids or fed ids")
    elif args.text is not None:
        prompt = post(args.server, "/tokenize", {"content": args.text, "add_special": False, "parse_special": True})["tokens"]
    elif args.ids:
        prompt = [int(x) for x in args.ids.replace(",", " ").split()]
    elif args.ids_from:
        prompt, _ = read_ids(args.ids_from, "prompt_ids")
    else:
        sys.exit("give --text, --ids, --ids-from or --force-from")
    if not prompt:
        sys.exit("the prompt holds no ids")

    try:
        props = get(args.server, "/props")
    except OSError as ex:
        props = {"error": str(ex)}
    server_info = {k: props.get(k) for k in ("build_info", "model_path", "total_slots") if k in props}

    if forced is None:
        steps = complete(args.server, prompt, args.tokens)
        fed = [s["token"] for s in steps]
    else:
        n = min(args.tokens, len(forced))
        steps = []
        for k in range(n):
            steps.extend(complete(args.server, prompt + forced[:k], 1))
            print(f"scored step {k + 1}/{n}", file=sys.stderr)
        fed = forced[:n]
    for k, s in enumerate(steps):
        s["step"] = k
        s["seq_len"] = len(prompt) + k

    record = {
        "source": "llama.cpp", "server": server_info, "prompt_text": args.text, "forced_from": args.force_from,
        "prompt_ids": prompt, "decoded_ids": [s["token"] for s in steps], "fed_ids": fed, "steps": steps,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"wrote {args.out}: {len(prompt)} prompt ids, {len(steps)} steps; argmax {record['decoded_ids']}")


if __name__ == "__main__":
    main()
