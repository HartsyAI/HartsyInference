"""Full-vocabulary comparison of two Qwen4 probe records without numpy: the stdlib twin of compare_probe.py for the case where both logits
files are given. Same arguments for that case, same summary keys.

    python compare_logits_stdlib.py <reference.json> <candidate.json> --ref-logits F --cand-logits F [--tie-band X] [--out summary.json]

Per step the KL(reference || candidate) over the full vocabulary, the two argmaxes and the reference's top-1 margin; a top-1
disagreement under --tie-band nats is a near-tie, not a flip. Slow (pure Python, about a second per step) but exact.
"""
import argparse
import array
import heapq
import json
import math
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    record["fed"] = record.get("fed_ids") or record.get("decoded_ids") or []
    return record


def rows(path, steps, vocab):
    """Yields each step's logits as an array('f'); the file is little-endian F32 [steps, vocab]."""
    with open(path, "rb") as f:
        for _ in range(steps):
            row = array.array("f")
            row.fromfile(f, vocab)
            if sys.byteorder == "big":
                row.byteswap()
            yield row


def log_softmax(row):
    top = max(row)
    total = math.fsum(math.exp(x - top) for x in row)
    shift = top + math.log(total)
    return [x - shift for x in row]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--ref-logits", required=True)
    parser.add_argument("--cand-logits", required=True)
    parser.add_argument("--tie-band", type=float, default=0.1)
    parser.add_argument("--out")
    args = parser.parse_args()
    ref, cand = load(args.reference), load(args.candidate)
    if ref["prompt_ids"] != cand["prompt_ids"]:
        sys.exit("the two records have different prompt_ids; nothing is comparable")
    vocab = min(ref["vocab"], cand["vocab"])
    steps = min(len(ref["steps"]), len(cand["steps"]))
    kls, flips, ties, first_diff, compared = [], 0, 0, None, 0
    for k, (r_row, c_row) in enumerate(zip(rows(args.ref_logits, len(ref["steps"]), ref["vocab"]),
                                           rows(args.cand_logits, len(cand["steps"]), cand["vocab"]))):
        if k >= steps or ref["fed"][:k] != cand["fed"][:k]:
            break
        r_lp, c_lp = log_softmax(r_row[:vocab]), log_softmax(c_row[:vocab])
        kl = math.fsum(math.exp(a) * (a - b) for a, b in zip(r_lp, c_lp))
        kls.append(max(kl, 0.0))
        order = heapq.nlargest(2, range(vocab), key=r_lp.__getitem__)
        r_top = order[0]
        c_top = max(range(vocab), key=c_lp.__getitem__)
        if r_top != c_top:
            if first_diff is None:
                first_diff = k
            if r_lp[order[0]] - r_lp[order[1]] < args.tie_band:
                ties += 1
            else:
                flips += 1
        compared += 1
    agree = (compared - flips - ties) / max(compared - ties, 1)
    summary = {"steps_compared": compared, "top1_agreement_excluding_ties": agree, "flips": flips, "near_ties": ties,
               "mean_kl": sum(kls) / len(kls) if kls else None, "max_kl": max(kls) if kls else None, "kl_kind": "full (stdlib)",
               "first_argmax_difference": first_diff, "gate_failures": [], "per_step_kl": kls}
    print({k: v for k, v in summary.items() if k != "per_step_kl"})
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
