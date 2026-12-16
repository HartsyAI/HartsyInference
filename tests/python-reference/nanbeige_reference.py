"""Reference logits for Nanbeige4.3-3B from the checkpoint's own NanbeigeForCausalLM (modeling_nanbeige.py at revision 2840e39d, loaded with trust_remote_code
after reading it: it imports only transformers and torch and makes no network, file or process calls).

Run in the hartsy-ref:cpu container (transformers 5.25.1, torch 2.7.1 CPU, no network), the model directory mounted read-only and a folder for the outputs:
  docker run --rm --network none --memory 20g -v <model dir>:/model:ro -v <folder with ids.json>:/work:ro -v <out folder>:/out hartsy-ref:cpu python -I /work/nanbeige_reference.py 6
ids.json is {"prompts": {"name": [token ids]}}. Float32 weights widened from the checkpoint's BF16; eager attention; no cache, so every step is a full forward.
"""
import json, sys, time
import torch
from transformers import AutoModelForCausalLM
torch.set_num_threads(8)
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained("/model", trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="eager")
model.eval()
cfg = model.config
print("loaded", round(time.time() - t0), "s", type(model).__name__, "loops", getattr(cfg, "num_loops", None), "skip", getattr(cfg, "skip_loop_final_norm", None), flush=True)
import transformers
prompts = json.load(open("/work/ids.json"))["prompts"]
out = {"checkpoint": "Nanbeige4.3-3B", "torch": torch.__version__, "transformers": transformers.__version__, "class": type(model).__name__, "prompts": {}}
def top(l, n=10):
    v, i = torch.topk(l, n)
    return [{"id": int(a), "logit": float(b)} for a, b in zip(i, v)]
with torch.no_grad():
    for name, ids in prompts.items():
        t1 = time.time()
        x = torch.tensor([ids])
        logits = model(input_ids=x, use_cache=False).logits[0, -1].float()
        logits.numpy().astype("<f4").tofile(f"/out/{name}.logits.bin")
        seq, cont, scores = list(ids), [], []
        cur = logits
        for _ in range(steps):
            nxt = int(torch.argmax(cur))
            lp = torch.log_softmax(cur.double(), -1)
            scores.append({"id": nxt, "logprob": float(lp[nxt]), "top_logit": float(cur[nxt])})
            cont.append(nxt); seq.append(nxt)
            cur = model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].float()
        out["prompts"][name] = {"ids": ids, "top": top(logits), "continuation": cont, "steps": scores, "seconds": round(time.time() - t1, 1)}
        print(name, cont, round(time.time() - t1), "s", flush=True)
json.dump(out, open("/out/nanbeige_reference.json", "w"), indent=1)
