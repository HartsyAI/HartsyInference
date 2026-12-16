"""Reference dump for Cohere Transcribe 2: the official modeling code transcribed to plain torch.

Source: transformers @ 1d95f4f02a6d2dbfbbe5373b8af2325449259d3a, models/cohere_asr_v2/modeling_cohere_asr_v2.py and
models/cohere_asr/feature_extraction_cohere_asr.py. transformers >= 5.27 is not installed here, so the parts the
checkpoint needs are written out; the result is checked against the transcripts in the repo's tests/samples.json.

usage: python ref_dump.py <model_dir> <out_dir> <dither> "<wav>|<language|auto>|<verbatim|clean>|<name>" ...  (writes <out_dir>/<name>.safetensors)
"""
import json
import os
import math
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from transformers.audio_utils import mel_filter_bank

EPS = 2.44140625e-10


def rms(x, w):
    x32 = x.float()
    return w * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + EPS))


def rope_tables(positions, dim, theta=10000.0):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    freqs = positions[:, None].float() * inv[None]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(q, k, cos, sin):
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def features(wave, dither):
    n = wave.shape[0]
    x = torch.from_numpy(wave).float()[None]
    if dither > 0:
        g = torch.Generator()
        g.manual_seed(n)
        x[0, :n] += dither * torch.randn(n, dtype=torch.float32, generator=g)
    x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], dim=1)
    window = torch.hann_window(400, periodic=False)
    stft = torch.stft(x, 512, hop_length=160, win_length=400, window=window, return_complex=True, pad_mode="constant")
    mag = torch.view_as_real(stft)
    mag = torch.sqrt(mag.pow(2).sum(-1)).pow(2)
    fb = mel_filter_bank(num_frequency_bins=257, num_mel_filters=128, min_frequency=0.0, max_frequency=8000.0,
                         sampling_rate=16000, norm="slaney", mel_scale="slaney").astype(np.float32)
    mel = torch.from_numpy(np.ascontiguousarray(fb.T)) @ mag
    mel = torch.log(mel + 2 ** -24).permute(0, 2, 1)  # [1, T+1, 128]
    length = n // 160
    mask = (torch.arange(mel.shape[1]) < length)[None, :, None]
    masked = mel * mask
    mean = masked.sum(1) / length
    var = ((masked - mean[:, None]) ** 2 * mask).sum(1) / (length - 1)
    std = torch.sqrt(var)[:, None]
    out = (mel - mean[:, None]) / (std + 1e-5) * mask
    return out, length


class Model:
    tap_layers = tuple(int(v) for v in os.environ.get("COHERE_TAPS", "0,8,24,47").split(","))

    def __init__(self, folder):
        self.cfg = json.load(open(f"{folder}/config.json"))
        self.w = {}
        with safe_open(f"{folder}/model.safetensors", "pt") as f:
            for k in f.keys():
                self.w[k] = f.get_tensor(k).float()
        self.enc = self.cfg["encoder_config"]
        self.dec = self.cfg["decoder_config"]

    def subsample(self, mel, length):
        w = self.w
        p = "encoder.pre_encode"
        x = mel[:, :length][:, None]  # [1,1,T,128]; the masked tail of the upstream tensor is zero padding
        x = F.silu(F.conv2d(x, w[f"{p}.conv.0.weight"], w[f"{p}.conv.0.bias"], stride=2, padding=1))
        for dw, pw in ((2, 3), (5, 6)):
            x = F.conv2d(x, w[f"{p}.conv.{dw}.weight"], w[f"{p}.conv.{dw}.bias"], stride=2, padding=1, groups=self.enc["subsampling_conv_channels"])
            x = F.silu(F.conv2d(x, w[f"{p}.conv.{pw}.weight"], w[f"{p}.conv.{pw}.bias"]))
        b, c, t, f = x.shape
        x = x.transpose(1, 2).reshape(b, t, c * f)
        return F.linear(x, w[f"{p}.out.weight"], w[f"{p}.out.bias"])

    def ffn(self, x, p):
        w = self.w
        g = F.linear(x, w[f"{p}.gate_proj.weight"], w[f"{p}.gate_proj.bias"])
        u = F.linear(x, w[f"{p}.up_proj.weight"], w[f"{p}.up_proj.bias"])
        return F.linear(F.silu(g) * u, w[f"{p}.down_proj.weight"], w[f"{p}.down_proj.bias"])

    def encoder(self, mel, length, taps):
        w = self.w
        c = self.enc
        h = self.subsample(mel, length)
        hs = [h]
        taps["subsample"] = h
        t = h.shape[1]
        heads, hd = c["num_attention_heads"], c["hidden_size"] // c["num_attention_heads"]
        cos, sin = rope_tables(torch.arange(t), hd)
        for i in range(c["num_hidden_layers"]):
            p = f"encoder.layers.{i}"
            r = h
            h = r + 0.5 * self.ffn(rms(h, w[f"{p}.norm_feed_forward1.weight"]), f"{p}.feed_forward1")
            r = h
            x = rms(h, w[f"{p}.norm_self_att.weight"])
            q = F.linear(x, w[f"{p}.self_attn.linear_q.weight"]).view(1, t, heads, hd)
            k = F.linear(x, w[f"{p}.self_attn.linear_k.weight"]).view(1, t, heads, hd)
            v = F.linear(x, w[f"{p}.self_attn.linear_v.weight"]).view(1, t, heads, hd).transpose(1, 2)
            q = rms(q, w[f"{p}.self_attn.q_norm.weight"]).transpose(1, 2)
            k = rms(k, w[f"{p}.self_attn.k_norm.weight"]).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            a = torch.softmax(q @ k.transpose(2, 3) * hd ** -0.5, dim=-1) @ v
            a = a.transpose(1, 2).reshape(1, t, -1)
            h = r + F.linear(a, w[f"{p}.self_attn.linear_out.weight"], w[f"{p}.self_attn.linear_out.bias"])
            r = h
            x = rms(h, w[f"{p}.norm_conv.weight"]).transpose(1, 2)
            x = F.glu(F.conv1d(x, w[f"{p}.conv.pointwise_conv1.weight"], w[f"{p}.conv.pointwise_conv1.bias"]), dim=1)
            x = F.conv1d(x, w[f"{p}.conv.depthwise_conv.weight"], w[f"{p}.conv.depthwise_conv.bias"], padding=4,
                         groups=c["hidden_size"])
            x = F.batch_norm(x, w[f"{p}.conv.batch_norm.running_mean"], w[f"{p}.conv.batch_norm.running_var"],
                             w[f"{p}.conv.batch_norm.weight"], w[f"{p}.conv.batch_norm.bias"], False, 0.0, 1e-5)
            x = F.conv1d(F.silu(x), w[f"{p}.conv.pointwise_conv2.weight"], w[f"{p}.conv.pointwise_conv2.bias"])
            h = r + x.transpose(1, 2)
            r = h
            h = r + 0.5 * self.ffn(rms(h, w[f"{p}.norm_feed_forward2.weight"]), f"{p}.feed_forward2")
            hs.append(h)
            if i in self.tap_layers:
                taps[f"layer{i}"] = h
        out = rms(h, w["encoder.final_norm.weight"])
        taps["encoder_out"] = out
        return out, hs

    def alignment(self, hs, mel, length):
        w = self.w
        a = self.cfg["alignment_head_config"]
        ctc = F.conv1d(hs[a["word_timestamp_layer"] + 1].transpose(1, 2), w["aux_ctc.heads.8.net.1.weight"],
                       w["aux_ctc.heads.8.net.1.bias"]).transpose(1, 2)
        e = F.linear(hs[a["word_boundary_layer"] + 1], w["aux_ctc.boundary_head.enc_proj.weight"],
                     w["aux_ctc.boundary_head.enc_proj.bias"])
        e = (e[:, :, None] + w["aux_ctc.boundary_head.sub"]).flatten(1, 2)
        if e.shape[1] < length:
            e = F.pad(e, (0, 0, 0, length - e.shape[1]))
        e = e[:, :length].transpose(1, 2)
        x = e + F.conv1d(mel[:, :length].transpose(1, 2), w["aux_ctc.boundary_head.mel_proj.weight"],
                         w["aux_ctc.boundary_head.mel_proj.bias"], padding=2)
        for i, d in enumerate(a["word_boundary_dilations"]):
            p = f"aux_ctc.boundary_head.blocks.{i}"
            y = F.group_norm(x, 1, w[f"{p}.norm.weight"], w[f"{p}.norm.bias"], eps=1e-5)
            y = F.conv1d(y, w[f"{p}.conv.weight"], w[f"{p}.conv.bias"], padding=d * 2, dilation=d)
            y = F.conv1d(F.gelu(y), w[f"{p}.pw.weight"], w[f"{p}.pw.bias"])
            x = x + y
        bound = F.conv1d(x, w["aux_ctc.boundary_head.out.weight"], w["aux_ctc.boundary_head.out.bias"]).transpose(1, 2)
        return ctc, bound

    def attn(self, x, kv, p, heads, kvheads, hd, cos=None, sin=None, causal=False, cache=None):
        w = self.w
        t = x.shape[1]
        q = rms(F.linear(x, w[f"{p}.q_proj.weight"]).view(1, t, heads, hd), w[f"{p}.q_norm.weight"]).transpose(1, 2)
        k = rms(F.linear(kv, w[f"{p}.k_proj.weight"]).view(1, kv.shape[1], kvheads, hd),
                w[f"{p}.k_norm.weight"]).transpose(1, 2)
        v = F.linear(kv, w[f"{p}.v_proj.weight"]).view(1, kv.shape[1], kvheads, hd).transpose(1, 2)
        if cos is not None:
            q, k = apply_rope(q, k, cos, sin)
        k = k.repeat_interleave(heads // kvheads, dim=1)
        v = v.repeat_interleave(heads // kvheads, dim=1)
        s = q @ k.transpose(2, 3) * hd ** -0.5
        if causal:
            s = s + torch.triu(torch.full((t, t), float("-inf")), 1)
        o = torch.softmax(s, dim=-1) @ v
        return F.linear(o.transpose(1, 2).reshape(1, t, -1), w[f"{p}.o_proj.weight"])

    def decode_logits(self, ids, enc_out):
        w = self.w
        d = self.dec
        pre = "transf_decoder._decoder"
        mem = F.linear(enc_out, w[f"{pre}.encoder_bridge.weight"])
        ids_t = torch.tensor(ids)[None]
        h = F.embedding(ids_t, w[f"{pre}.embedding.token_embedding.weight"])
        t = h.shape[1]
        cos, sin = rope_tables(torch.arange(t), d["head_dim"])
        for i in range(d["num_hidden_layers"]):
            p = f"{pre}.layers.{i}"
            h = h + self.attn(rms(h, w[f"{p}.self_norm.weight"]), rms(h, w[f"{p}.self_norm.weight"]),
                              f"{p}.self_attention", d["num_attention_heads"], d["num_key_value_heads"],
                              d["head_dim"], cos, sin, causal=True)
            h = h + self.attn(rms(h, w[f"{p}.cross_norm.weight"]), mem, f"{p}.cross_attention",
                              d["num_attention_heads"], d["num_attention_heads"], d["head_dim"])
            x = rms(h, w[f"{p}.ffn_norm.weight"])
            h = h + F.linear(F.silu(F.linear(x, w[f"{p}.ffn.gate_proj.weight"])) *
                             F.linear(x, w[f"{p}.ffn.up_proj.weight"]), w[f"{p}.ffn.down_proj.weight"])
        h = rms(h, w[f"{pre}.final_norm.weight"])
        return F.linear(h, w[f"{pre}.embedding.token_embedding.weight"])[0]


def run_one(model, tok, wav, lang, mode, dither, out):
    wave, sr = sf.read(wav, dtype="float32")
    assert sr == 16000 and wave.ndim == 1
    taps = {}
    with torch.no_grad():
        mel, length = features(wave, dither)
        taps["mel"] = mel[:, :length]
        enc, hs = model.encoder(mel, length, taps)
        ctc, bound = model.alignment(hs, mel, length)
        taps["ctc_logits"], taps["boundary_logits"] = ctc, bound
        language = "<|unklang|>" if lang == "auto" else f"<|{lang}|>"
        prompt = [tok.token_to_id(t) for t in
                  ("\u2581", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{mode}|>", language)]
        ids = list(prompt)
        first = None
        for _ in range(512 - len(ids)):
            logits = model.decode_logits(ids, enc)
            if first is None:
                first = logits
            nxt = int(logits[-1].argmax())
            ids.append(nxt)
            if nxt == 3:
                break
        taps["prompt_logits"] = first
        taps["final_step_logits"] = logits
    text = tok.decode(ids[len(prompt):], skip_special_tokens=True).strip()
    tensors = {k: np.ascontiguousarray(v.numpy().astype(np.float32)) for k, v in taps.items()}
    tensors["ids"] = np.array(ids, dtype=np.int64)
    tensors["prompt_len"] = np.array([len(prompt)], dtype=np.int64)
    save_file(tensors, out)
    print(json.dumps({"wav": wav, "ids": ids[len(prompt):], "text": text}, ensure_ascii=False), flush=True)


def main():
    """args: model_dir out_dir dither spec... where spec = <wav>:<language|auto>:<verbatim|clean>:<name>"""
    folder, out_dir, dither = sys.argv[1], sys.argv[2], float(sys.argv[3])
    tok = Tokenizer.from_file(f"{folder}/ref/tokenizer_old.json")
    model = Model(folder)
    for spec in sys.argv[4:]:
        wav, lang, mode, name = spec.split("|")
        run_one(model, tok, wav, lang, mode, dither, f"{out_dir}/{name}.safetensors")


if __name__ == "__main__":
    main()
