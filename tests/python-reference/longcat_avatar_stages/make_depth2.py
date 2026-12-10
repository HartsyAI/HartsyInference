"""Writes a two-block copy of the released LongCat-Video-Avatar 1.6 INT8 DiT and its LoRAs: every tensor outside the blocks and
blocks 0-1, copied byte for byte out of the verified release shards, with config.json's depth set to 2.

  python make_depth2.py <release root> <output root>
"""
import json
import os
import struct
import sys

source, out = sys.argv[1], sys.argv[2]


def keep(key):
    if key.startswith("blocks."):
        return key.split(".")[1] in ("0", "1")
    if "___lorahyphen___blocks___lorahyphen___" in key:
        return key.split("___lorahyphen___")[2] in ("0", "1")
    return True


def subset(source_path, target_path):
    with open(source_path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
        header.pop("__metadata__", None)
        chosen = sorted((k for k in header if keep(k)), key=lambda k: header[k]["data_offsets"][0])
        new, offset = {}, 0
        for key in chosen:
            begin, end = header[key]["data_offsets"]
            new[key] = {"dtype": header[key]["dtype"], "shape": header[key]["shape"], "data_offsets": [offset, offset + end - begin]}
            offset += end - begin
        text = json.dumps(new, separators=(",", ":")).encode()
        text += b" " * ((8 - len(text) % 8) % 8)
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, "wb") as target:
            target.write(struct.pack("<Q", len(text)))
            target.write(text)
            for key in chosen:
                begin, end = header[key]["data_offsets"]
                handle.seek(8 + length + begin)
                data = handle.read(end - begin)
                assert len(data) == end - begin, key
                target.write(data)
    return chosen


folder = os.path.join(source, "base_model_int8")
target = os.path.join(out, "base_model_int8")
index = json.load(open(os.path.join(folder, "quantized_model.safetensors.index.json")))
wanted = {k: s for k, s in index["weight_map"].items() if keep(k)}
written = {}
for shard in sorted(set(wanted.values())):
    for key in subset(os.path.join(folder, shard), os.path.join(target, shard)):
        written[key] = shard
assert written == wanted, (sorted(set(wanted) - set(written))[:5], sorted(set(written) - set(wanted))[:5])
with open(os.path.join(target, "quantized_model.safetensors.index.json"), "w") as handle:
    json.dump({"metadata": {}, "weight_map": written}, handle, indent=1)
config = json.load(open(os.path.join(folder, "config.json")))
assert config["depth"] == 48
config["depth"] = 2
with open(os.path.join(target, "config.json"), "w") as handle:
    json.dump(config, handle, indent=2)
with open(os.path.join(folder, "quantization_config.json")) as a, open(os.path.join(target, "quantization_config.json"), "w") as b:
    b.write(a.read())
print(f"DiT: {len(written)} tensors from {sorted(set(written.values()))}")
for name in ("loraA", "loraB"):
    chosen = subset(os.path.join(source, name, "lora.safetensors"), os.path.join(out, name, "lora.safetensors"))
    print(f"{name}: {len(chosen)} tensors")
