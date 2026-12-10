"""Compares two Qwen4 next-token records step by step: a reference and a candidate, each a JSON written by the engine's
Qwen4RealWeightsGpuTests probe, llamacpp_reference.py or dump_real_reference.py.

    python compare_probe.py <reference.json> <candidate.json> [--ref-logits F] [--cand-logits F] [--tie-band X]
                            [--min-top1 X] [--max-mean-kl X] [--max-top1-delta X] [--out summary.json]

Only steps whose context (prompt plus fed ids so far) is the same in both records are compared, so teacher-force one run on the
other (QWEN4_FORCE_FROM, --force-from) to compare every step. Per step it reports the two argmaxes, the reference's top-1 margin,
the candidate's log-probability of the reference's top-1 token, the top-5 overlap and, when the candidate's logits file is given,
a top-20 KL (with the probability mass those 20 cover). With both logits files the full-vocabulary KL is reported as well. A top-1
disagreement where the reference margin is under --tie-band is counted as a near-tie, not a flip.

The top-20 KL is the KL divergence of the coarse-grained pair: the reference's 20 tokens one by one, plus one bucket holding the rest
of the vocabulary under each distribution. It is never negative, so a mean over steps cannot be met by steps cancelling, and it is
never more than the full KL, so it is a lower bound on it.

Gates are optional and fixed by the caller before the run; with any gate given the exit code is 1 when one fails. Stdlib only, plus
numpy when a logits file is given.
"""
import argparse
import json
import math
import sys

try:
    import numpy as np
except ImportError:   # only the logits files need it
    np = None


def load(path):
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    for key in ("prompt_ids", "steps"):
        if key not in record:
            sys.exit(f"{path}: no '{key}'; not a probe or reference record")
    record["fed"] = record.get("fed_ids") or record.get("decoded_ids") or []
    return record


def logits_rows(path, steps, vocab):
    if not vocab:
        sys.exit(f"{path}: the record beside it gives no vocab size")
    data = np.fromfile(path, dtype="<f4")
    if data.size != steps * vocab:
        sys.exit(f"{path}: {data.size} floats, expected {steps} steps x {vocab} vocab")
    return data.reshape(steps, vocab).astype(np.float64)


def log_softmax(rows):
    rows = rows - rows.max(axis=1, keepdims=True)
    return rows - np.log(np.exp(rows).sum(axis=1, keepdims=True))


def log_sum_exp(values):
    top = values.max()
    return float(top + np.log(np.exp(values - top).sum()))


def coarse_kl(ref_top, ref_logprobs, cand_row):
    """KL(reference || candidate) over the reference's top tokens plus one bucket for the rest of the vocabulary. The reference side
    needs only its top log-probabilities; the candidate side is read from its full log-softmax row."""
    head = sum(math.exp(lr) * (lr - float(cand_row[t])) for lr, t in zip(ref_logprobs, ref_top))
    ref_tail = 1.0 - sum(math.exp(lr) for lr in ref_logprobs)
    if ref_tail > 0.0:
        rest = np.ones(cand_row.shape[0], dtype=bool)
        rest[list(ref_top)] = False
        # The candidate's tail in log space: 1 - Q underflows when the top 20 hold nearly all of its mass.
        head += ref_tail * (math.log(ref_tail) - log_sum_exp(cand_row[rest]))
    # Non-negative in exact arithmetic; the reference's log-probabilities arrive rounded, so clamp the last few ulps.
    return max(head, 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--ref-logits", help="the reference's logits file; with --cand-logits, the KL is over the full vocabulary")
    parser.add_argument("--cand-logits")
    parser.add_argument("--tie-band", type=float, default=0.1, help="reference top-1 margin (nats) under which a flip is a near-tie")
    parser.add_argument("--min-top1", type=float, help="gate: top-1 agreement over compared steps, ties excluded")
    parser.add_argument("--max-mean-kl", type=float, help="gate: mean KL (full when both logits files are given, else top-20 plus tail)")
    parser.add_argument("--max-top1-delta", type=float, help="gate: mean |logprob difference| of the reference top-1 token")
    parser.add_argument("--out")
    args = parser.parse_args()

    ref, cand = load(args.reference), load(args.candidate)
    if ref["prompt_ids"] != cand["prompt_ids"]:
        sys.exit("the two records have different prompt_ids; nothing is comparable")
    if args.ref_logits and not args.cand_logits:
        sys.exit("--ref-logits is used only with --cand-logits (the full KL needs both)")
    if args.cand_logits and np is None:
        sys.exit("a logits file needs numpy")
    # Each file is read at its own record's vocab. Two runtimes can pad the output rows differently (the GGUF and the Hugging Face
    # release need not agree), so every logits row is cut to the shorter of the two records' vocabs before the softmax, also when
    # only one file is given.
    cand_raw = logits_rows(args.cand_logits, len(cand["steps"]), cand.get("vocab")) if args.cand_logits else None
    ref_raw = logits_rows(args.ref_logits, len(ref["steps"]), ref.get("vocab")) if args.ref_logits else None
    widths = [r.shape[1] for r in (cand_raw, ref_raw) if r is not None]
    common = min(widths + [v for v in (ref.get("vocab"), cand.get("vocab")) if v]) if widths else None
    if widths and any(w != common for w in widths):
        print(f"note: vocab {ref.get('vocab')} (reference) and {cand.get('vocab')} (candidate); logits cut to {common}", file=sys.stderr)
    cand_lp = log_softmax(cand_raw[:, :common]) if cand_raw is not None else None
    ref_lp = log_softmax(ref_raw[:, :common]) if ref_raw is not None else None

    rows, flips, ties = [], 0, 0
    steps = min(len(ref["steps"]), len(cand["steps"]))
    for k in range(steps):
        # Step k's context is the prompt plus the first k fed ids; a record that does not list them cannot be compared past step 0.
        if len(ref["fed"]) < k or len(cand["fed"]) < k or ref["fed"][:k] != cand["fed"][:k]:
            break   # the contexts part here; later steps are not comparable
        r, c = ref["steps"][k], cand["steps"][k]
        r_top, r_lp = r["top_ids"], r["top_logprobs"]
        margin = r_lp[0] - r_lp[1] if len(r_lp) > 1 else math.inf
        if cand_lp is not None:
            c_of_ref_top = float(cand_lp[k][r_top[0]])
        else:
            c_map = dict(zip(c["top_ids"], c["top_logprobs"]))
            c_of_ref_top = c_map.get(r_top[0])
        row = {
            "step": k, "ref_top1": r_top[0], "cand_top1": c["top_ids"][0], "ref_margin": round(margin, 4),
            "ref_top1_logprob": round(r_lp[0], 4),
            "cand_logprob_of_ref_top1": None if c_of_ref_top is None else round(c_of_ref_top, 4),
            "top5_overlap": len(set(r_top[:5]) & set(c["top_ids"][:5])),
        }
        if cand_lp is not None:
            row["top20_mass"] = round(sum(math.exp(v) for v in r_lp), 4)
            row["kl_top20"] = coarse_kl(r_top, r_lp, cand_lp[k])
        if ref_lp is not None and cand_lp is not None:
            row["kl_full"] = float((np.exp(ref_lp[k]) * (ref_lp[k] - cand_lp[k])).sum())
        if row["ref_top1"] != row["cand_top1"]:
            if margin < args.tie_band:
                ties += 1
                row["flip"] = "near-tie"
            else:
                flips += 1
                row["flip"] = "flip"
        rows.append(row)

    if not rows:
        sys.exit("no step shares a context; teacher-force one run on the other")
    n = len(rows)
    decided = n - ties
    agreement = (decided - flips) / decided if decided else 1.0
    deltas = [abs(r["ref_top1_logprob"] - r["cand_logprob_of_ref_top1"]) for r in rows if r["cand_logprob_of_ref_top1"] is not None]
    # Without the candidate's logits, a step whose reference top-1 is outside the candidate's top 20 has no delta: the steps that
    # disagree most would drop out of the mean, so the delta gate refuses to pass with any of them.
    missing_deltas = n - len(deltas)
    kls = [r.get("kl_full", r.get("kl_top20")) for r in rows if ("kl_full" in r or "kl_top20" in r)]
    first_greedy_split = next((k for k, (a, b) in enumerate(zip(ref.get("decoded_ids", []), cand.get("decoded_ids", []))) if a != b), None)
    summary = {
        "reference": args.reference, "candidate": args.candidate, "steps_compared": n, "steps_total": steps,
        "top1_agreement_excluding_ties": round(agreement, 4), "flips": flips, "near_ties": ties, "tie_band": args.tie_band,
        "mean_abs_top1_logprob_delta": round(sum(deltas) / len(deltas), 5) if deltas else None,
        "max_abs_top1_logprob_delta": round(max(deltas), 5) if deltas else None, "steps_without_top1_delta": missing_deltas,
        "mean_kl": round(sum(kls) / len(kls), 6) if kls else None, "max_kl": round(max(kls), 6) if kls else None,
        "kl_kind": "full" if ref_lp is not None and cand_lp is not None else ("top20+tail" if cand_lp is not None else None),
        "first_argmax_difference": first_greedy_split, "rows": rows,
    }

    failures = []
    if args.min_top1 is not None and agreement < args.min_top1:
        failures.append(f"top-1 agreement {agreement:.4f} < {args.min_top1}")
    if args.max_mean_kl is not None and (summary["mean_kl"] is None or summary["mean_kl"] > args.max_mean_kl):
        failures.append(f"mean KL {summary['mean_kl']} > {args.max_mean_kl}" if summary["mean_kl"] is not None
                        else "no KL: the gate needs the candidate's logits file")
    if args.max_top1_delta is not None:
        if missing_deltas:
            failures.append(f"{missing_deltas} step(s) have the reference's top-1 outside the candidate's top 20; "
                            "the delta gate needs the candidate's logits file")
        elif summary["mean_abs_top1_logprob_delta"] is None or summary["mean_abs_top1_logprob_delta"] > args.max_top1_delta:
            failures.append(f"mean |top-1 logprob delta| {summary['mean_abs_top1_logprob_delta']} > {args.max_top1_delta}")
    summary["gate_failures"] = failures

    print(f"{'step':>4} {'ref':>7} {'cand':>7} {'margin':>8} {'ref_lp':>8} {'cand_lp':>8} {'top5':>4} {'kl':>9}  note")
    for r in rows:
        kl = r.get("kl_full", r.get("kl_top20"))
        print(f"{r['step']:>4} {r['ref_top1']:>7} {r['cand_top1']:>7} {r['ref_margin']:>8.3f} {r['ref_top1_logprob']:>8.3f} "
              f"{'' if r['cand_logprob_of_ref_top1'] is None else format(r['cand_logprob_of_ref_top1'], '8.3f'):>8} "
              f"{r['top5_overlap']:>4} {'' if kl is None else format(kl, '9.2e'):>9}  {r.get('flip', '')}")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if failures:
        print("GATE FAILED: " + "; ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
