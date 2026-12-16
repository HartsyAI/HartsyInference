"""Nemotron 3.5 Decision 8B through the checkpoint's own code: decision_utils.prepare_decisions and, with --model, NemotronForDecision.system_one.

Reads the BF16 release nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 @ 23d5cfcf from a folder, with trust_remote_code. The remote code was read before it was run: it imports
torch, transformers and the standard library only. Run in the hartsy-ref:cpu container (transformers 5.25.1, torch 2.7.1 CPU, no network, files read-only):

  docker run --rm --network none -e HF_HUB_OFFLINE=1 -v <BF16 dir>:/model:ro -v <folder with the request files>:/in:ro -v <output folder>:/out hartsy-ref:cpu \
      python -I /in/nemotron_decision_upstream.py --requests /in/nemotron_decision_requests.json --out /out/upstream.json [--model]

--model loads the weights in bfloat16 (16 GB of RAM) and answers each request; without it only the token ids of every read are written.
Output: {case: {"ids": [one id list per question], "answers": ..., "usage": ...}}.
"""

import argparse
import json
import sys
import time

MODEL_DIR = "/model"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, MODEL_DIR)
    import torch
    from transformers import AutoTokenizer

    import decision_utils

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    config = decision_utils.DecisionConfig.from_pretrained(MODEL_DIR)
    config.validate()
    cases = []
    for path in args.requests:
        cases.extend(json.load(open(path, encoding="utf-8")))

    model = None
    if args.model:
        from transformers import AutoModel

        started = time.time()
        model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.bfloat16)
        model.eval()
        print(f"loaded in {time.time() - started:.0f} s", flush=True)

    result = {}
    for case in cases:
        request = case["request"]
        batches = decision_utils.prepare_decisions(request, tokenizer, config, 262144)
        entry = {"ids": [b.model_inputs["input_ids"][0].tolist() for b in batches]}
        if model is not None:
            started = time.time()
            out = model.system_one(state=request["state"], questions=request["questions"], tokenizer=tokenizer)
            entry["answers"] = out["answers"]
            entry["usage"] = out["usage"]
            entry["seconds"] = round(time.time() - started, 1)
        result[case["name"]] = entry
        print(case["name"], [len(i) for i in entry["ids"]], entry.get("seconds", ""), flush=True)
    json.dump(result, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"torch": torch.__version__}))


if __name__ == "__main__":
    main()
