"""Reference ("oracle") dump for Depth Anything 3 (DA3-SMALL or DA3-BASE, any-view DualDPT + camera decoder), fp32 on CPU.

Runs the OFFICIAL model code (ByteDance-Seed/Depth-Anything-3, pinned commit below) and writes one .npy per array (a folder) with every stage a
C# parity test needs: normalized inputs, embeddings, block outputs, q/k after qk-norm and RoPE, reference-view selection
metrics, the four backbone taps (patch features + camera tokens), head internals, and the final depth / confidence / ray /
ray confidence / pose encoding / extrinsics / intrinsics.

Source: clone https://github.com/ByteDance-Seed/Depth-Anything-3, `git checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`
into an EMPTY directory and pass it as --src (it is treated as untrusted data and is never used as the working directory).

    python -I tests/python-reference/dump_depth_anything3.py --src <clone> \
        --weights E:/Models/HartsyInference/Vision/DA3-SMALL/model.safetensors \
        --image docs/Research/images/world-viewer-w-held.jpg \
        --out E:/Models/HartsyInference/Vision/DA3-SMALL/reference

Third-party imports the official model modules need but this host does not have are stubbed IN THIS SCRIPT ONLY (sys.modules):
  addict (Dict = dict subclass with attribute access) and omegaconf (names only; the net is built from config.json kwargs, so
  no OmegaConf call is ever executed). Nothing else is stubbed; no numerics are touched. xformers is not imported by the
  model code on this path (attention uses F.scaled_dot_product_attention; the MLP FFN is plain torch).

Pre-processing note: the official input processor (cv2 resize to 504 + multiple-of-14 rule) is NOT used. Each view is resized
with PIL BICUBIC to a fixed 378x280 (W x H, multiples of 14) and normalized with ImageNet mean/std in float32. The C# side
compares on the saved, already-normalized tensor `<case>_input` (so the resize method does not matter for parity).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import struct
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
H, W = 280, 378  # multiples of 14 -> patch grid 20 x 27
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------------------------------------------------
# Shims for the two missing third-party modules (see module docstring).
# --------------------------------------------------------------------------------------------------------------------
class _AttrDict(dict):
    """Minimal addict.Dict: dict subclass with attribute get/set/del and recursive conversion of nested plain dicts."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        for k, v in dict(*args, **kwargs).items():
            self[k] = v

    def __setitem__(self, key, value):
        if isinstance(value, dict) and not isinstance(value, _AttrDict):
            value = _AttrDict(value)
        super().__setitem__(key, value)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            # addict returns an empty Dict for missing keys; the official code only uses `in`/hasattr-free access.
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name)


def install_shims() -> list[str]:
    stubbed = []
    addict = types.ModuleType("addict")
    addict.Dict = _AttrDict
    sys.modules["addict"] = addict
    stubbed.append("addict")
    omegaconf = types.ModuleType("omegaconf")

    class _Placeholder:  # only referenced in annotations / isinstance checks inside cfg.py, never called on our path
        def __init__(self, *a, **k):
            raise RuntimeError("omegaconf stub: config objects are not supported")

    class _OmegaConf:
        @staticmethod
        def register_new_resolver(*a, **k):
            return None

        @staticmethod
        def create(*a, **k):
            raise RuntimeError("omegaconf stub: OmegaConf.create is not supported")

    omegaconf.DictConfig = _Placeholder
    omegaconf.ListConfig = _Placeholder
    omegaconf.OmegaConf = _OmegaConf
    sys.modules["omegaconf"] = omegaconf
    stubbed.append("omegaconf")
    return stubbed


# --------------------------------------------------------------------------------------------------------------------
# Model construction and weight loading
# --------------------------------------------------------------------------------------------------------------------
def build_object(spec: dict):
    """Mimics depth_anything_3.cfg.create_object for args == as_params (omegaconf is stubbed, so do it by hand)."""
    spec = dict(spec)
    obj = spec.pop("__object__")
    assert obj.get("args", "as_config") == "as_params", obj
    cls = getattr(importlib.import_module(obj["path"]), obj["name"])
    kwargs = {k: (build_object(v) if isinstance(v, dict) and "__object__" in v else v) for k, v in spec.items()}
    return cls(**kwargs)


def load_net(weights: Path, config_json: Path):
    from safetensors import safe_open

    cfg = json.loads(config_json.read_text())["config"]
    spec = dict(cfg)
    obj = spec.pop("__object__")
    assert obj["name"] == "DepthAnything3Net"
    parts = {k: build_object(v) for k, v in spec.items()}
    net_cls = getattr(importlib.import_module(obj["path"]), obj["name"])
    net = net_cls(net=parts["net"], head=parts["head"], cam_dec=parts.get("cam_dec"), cam_enc=parts.get("cam_enc"))

    sd = {}
    with safe_open(str(weights), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    # Resolve the shared-tensor aliases stored in __metadata__ (alias name -> stored name).
    aliased = 0
    for alias, target in meta.items():
        if alias not in sd and target in sd:
            sd[alias] = sd[target]
            aliased += 1
    assert all(k.startswith("model.") for k in sd)
    sd = {k[len("model."):]: v for k, v in sd.items()}
    result = net.load_state_dict(sd, strict=False)
    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)
    # strict check: nothing may be missing; only gs_* may be unexpected (the small checkpoint has none).
    assert not missing, f"missing keys: {missing[:10]}"
    assert all(k.startswith(("gs_head.", "gs_adapter.")) for k in unexpected), f"unexpected keys: {unexpected[:10]}"
    net.eval()
    return net, {"aliased": aliased, "n_tensors": len(sd), "unexpected": unexpected}


# --------------------------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------------------------
def make_views(image_path: Path) -> dict[str, Image.Image]:
    """Natural-looking views of one photo. The source jpg has black bars and a text overlay; crop to the clean scene band."""
    img = Image.open(image_path).convert("RGB")
    band_top, band_bottom = 40, 515  # rows free of letterbox bars and the HUD text
    crop_w, crop_h = 641, band_bottom - band_top  # aspect 641/475 = 1.349 ~ 378/280

    def crop(x0):
        return img.crop((x0, band_top, x0 + crop_w, band_bottom))

    return {
        "v1": crop(200),
        "v2": crop(300),  # horizontally shifted by 100 px
        "v3": crop(80).transpose(Image.FLIP_LEFT_RIGHT),  # shifted the other way and mirrored
    }


def preprocess(im: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    im = im.resize((W, H), Image.BICUBIC)
    u8 = np.asarray(im, dtype=np.uint8)  # H, W, 3
    x = u8.astype(np.float32) / np.float32(255.0)
    x = (x - MEAN) / STD
    return u8, np.ascontiguousarray(x.transpose(2, 0, 1)).astype(np.float32)


# --------------------------------------------------------------------------------------------------------------------
# Instrumentation
# --------------------------------------------------------------------------------------------------------------------
def np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.float32).cpu().numpy().copy()


class Recorder:
    """Installs hooks once; `reset()` before each run, `grab()` after."""

    BLOCKS = (0, 2, 3, 4, 5, 6, 11)
    ROPE_BLOCKS = (4, 5)

    def __init__(self, net):
        self.net = net
        self.cur_S = 1
        self.store: dict[str, np.ndarray] = {}
        self.sel_calls: list[torch.Tensor] = []
        self.head_pe_calls: list[np.ndarray] = []
        self.norm_calls: list[np.ndarray] = []
        self.head_raw: dict[str, np.ndarray] = {}
        self._install()

    def reset(self):
        self.store.clear()
        self.sel_calls.clear()
        self.head_pe_calls.clear()
        self.norm_calls.clear()
        self.head_raw.clear()
        for r in self._rope_wrappers:
            r.calls.clear()

    def _put(self, key, t):
        self.store[key] = np32(t)

    def _install(self):
        net = self.net
        vt = importlib.import_module("depth_anything_3.model.dinov2.vision_transformer")
        pre = net.backbone.pretrained

        # embeddings (after pos-embed add): [S, 1+N, C]
        orig_prepare = pre.prepare_tokens_with_masks

        def prepare(x, *a, **k):
            out = orig_prepare(x, *a, **k)
            self._put("embed", out[0])
            return out

        pre.prepare_tokens_with_masks = prepare

        # block outputs / block 4 input (after reorder + camera-token injection). NOTE: after the reference-view reorder
        # (S >= 3) blocks >= 3 are in PROCESSED order (reference view first), see `perm`.
        for k in self.BLOCKS:
            blk = pre.blocks[k]

            def post(mod, inp, out, k=k):
                # local blocks see (S, n, C); global blocks see (1, S*n, C): reshape both to (S, n, C) using the cls layout
                S = self.cur_S
                self._put(f"blk{k}", out.reshape(S, -1, out.shape[-1]))

            blk.register_forward_hook(post)
        pre.blocks[4].register_forward_pre_hook(
            lambda mod, args: self._put("blk4_in", args[0].reshape(self.cur_S, -1, args[0].shape[-1]))
        )

        # q/k after qk-norm (pre-rope) and after rope for blocks 4 (local) and 5 (global)
        self._rope_wrappers = []
        for k in self.ROPE_BLOCKS:
            attn = pre.blocks[k].attn
            attn.q_norm.register_forward_hook(lambda m, i, o, k=k: self._put(f"blk{k}_q_norm", o))
            attn.k_norm.register_forward_hook(lambda m, i, o, k=k: self._put(f"blk{k}_k_norm", o))
            wrapper = _RopeSpy(attn.rope)
            attn.rope = wrapper
            self._rope_wrappers.append(wrapper)

        # reference view selection: wrap the function the transformer module actually calls
        orig_select = vt.select_reference_view

        def select(x, strategy="saddle_balanced"):
            self.store["ref_in_cls"] = np32(x[0, :, 0])  # [S, C] cls tokens that feed the metrics (input of block 3)
            b = orig_select(x, strategy=strategy)
            self.sel_calls.append(b.clone())
            return b

        vt.select_reference_view = select

        # backbone taps: (patch feats [B,S,N,2C], cam token [B,S,2C]) x4
        def bb_hook(mod, inp, out):
            feats, _aux = out
            for i, (f, c) in enumerate(feats):
                self._put(f"tap{i}_feat", f[0])
                self._put(f"tap{i}_cam", c[0])

        net.backbone.register_forward_hook(bb_hook)

        # head internals
        head = net.head
        head.norm.register_forward_hook(lambda m, i, o: self.norm_calls.append(np32(o)))
        for i, m in enumerate(head.projects):
            m.register_forward_hook(lambda m, ii, o, i=i: self._put(f"head_proj{i}", o))
        for i, m in enumerate(head.resize_layers):
            m.register_forward_hook(lambda m, ii, o, i=i: self._put(f"head_resize{i}", o))
        for i in range(1, 5):
            getattr(head.scratch, f"layer{i}_rn").register_forward_hook(
                lambda m, ii, o, i=i: self._put(f"head_layer{i}_rn", o)
            )
            getattr(head.scratch, f"refinenet{i}").register_forward_hook(
                lambda m, ii, o, i=i: self._put(f"head_path_{i}", o)
            )
            getattr(head.scratch, f"refinenet{i}_aux").register_forward_hook(
                lambda m, ii, o, i=i: self._put(f"head_aux_path_{i}", o)
            )
        head.scratch.output_conv1.register_forward_hook(lambda m, i, o: self._put("head_out_conv1", o))
        head.scratch.output_conv2.register_forward_hook(lambda m, i, o: self._put("head_main_logits", o))
        head.scratch.output_conv1_aux[-1].register_forward_hook(lambda m, i, o: self._put("head_aux_out_conv1", o))
        head.scratch.output_conv2_aux[-1].register_forward_hook(lambda m, i, o: self._put("head_aux_logits", o))
        # UV pos-embed additions, in call order: 4 stages (after 1x1 projects), fused main, last aux
        orig_pe = head._add_pos_embed

        def add_pe(x, w, h, ratio=0.1):
            y = orig_pe(x, w, h, ratio)
            self.head_pe_calls.append(np32(y))
            return y

        head._add_pos_embed = add_pe

        # raw head output (the net deletes ray / ray_conf afterwards), and camera decoder output
        def head_hook(mod, inp, out):
            for k, v in out.items():
                self.head_raw[k] = np32(v)

        head.register_forward_hook(head_hook)
        net.cam_dec.register_forward_hook(lambda m, i, o: self._put("pose_enc", o))


class _RopeSpy(torch.nn.Module):
    """Wraps the shared RotaryPositionEmbedding2D to record its outputs (call order: q then k per attention call)."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls: list[np.ndarray] = []

    def forward(self, tokens, positions):
        out = self.inner(tokens, positions)
        self.calls.append(np32(out))
        return out


# --------------------------------------------------------------------------------------------------------------------
def saddle_metrics(cls: torch.Tensor) -> dict[str, np.ndarray]:
    """Independent re-computation of the saddle_balanced intermediates (cls: [S, C]); mirrors reference_view_selector.py."""
    S = cls.shape[0]
    f = cls / cls.norm(dim=-1, keepdim=True)
    sim = f @ f.T
    sim_no_diag = sim - torch.eye(S)
    sim_score = sim_no_diag.sum(-1) / (S - 1)
    feat_norm = cls.norm(dim=-1)
    feat_var = f.var(dim=-1)

    def nm(m):
        return (m - m.min()) / (m.max() - m.min() + 1e-8)

    balance = (nm(sim_score) - 0.5).abs() + (nm(feat_norm) - 0.5).abs() + (nm(feat_var) - 0.5).abs()
    return {
        "sim": sim, "sim_score": sim_score, "feat_norm": feat_norm, "feat_var": feat_var,
        "sim_score_norm": nm(sim_score), "norm_norm": nm(feat_norm), "var_norm": nm(feat_var),
        "balance_score": balance, "argmin": balance.argmin(),
    }


def run_case(name, x, strategy, rec, net, out: dict, light: bool):
    """x: [S,3,H,W] normalized float32 tensor. Appends keys `<name>_*` to `out`."""
    from depth_anything_3.model.reference_view_selector import reorder_by_reference
    from depth_anything_3.model.utils.transform import pose_encoding_to_extri_intri

    S = x.shape[0]
    rec.reset()
    rec.cur_S = S
    t0 = time.time()
    res = net(x[None], ref_view_strategy=strategy)
    dt = time.time() - t0

    ran = len(rec.sel_calls) > 0
    b_idx = int(rec.sel_calls[0][0]) if ran else 0
    perm = reorder_by_reference(torch.arange(S)[None, :, None], torch.tensor([b_idx]))[0, :, 0].numpy() if S > 1 else np.zeros(1, int)

    P = f"{name}_"
    out[P + "strategy"] = np.array(strategy)
    out[P + "ref_selection_ran"] = np.array(int(ran), dtype=np.int64)
    out[P + "b_idx"] = np.array(b_idx, dtype=np.int64)
    out[P + "perm"] = perm.astype(np.int64)  # processed position -> original view index (blocks >= 3 are in this order)
    if ran and strategy == "saddle_balanced":
        m = saddle_metrics(torch.from_numpy(rec.store["ref_in_cls"]))
        assert int(m["argmin"]) == b_idx, (int(m["argmin"]), b_idx)
        for k, v in m.items():
            out[P + "ref_" + k] = np32(torch.as_tensor(v))
    if ran:
        out[P + "ref_in_cls"] = rec.store["ref_in_cls"]

    st = rec.store
    for i in range(4):
        out[P + f"tap{i}_feat"] = st[f"tap{i}_feat"]  # [S, N, 2C]: [..., :C] local (un-normed), [..., C:] normed
        out[P + f"tap{i}_cam"] = st[f"tap{i}_cam"]  # [S, 2C] token 0 of the concat, taken before the norm
    out[P + "depth"] = np32(res.depth[0])
    out[P + "depth_conf"] = np32(res.depth_conf[0])
    out[P + "ray"] = rec.head_raw["ray"][0]  # [S, h, w, 6] (h,w = 8 x patch grid)
    out[P + "ray_conf"] = rec.head_raw["ray_conf"][0]
    out[P + "pose_enc"] = st["pose_enc"][0]
    c2w, _ = pose_encoding_to_extri_intri(torch.from_numpy(st["pose_enc"]), (H, W))
    out[P + "c2w_3x4"] = np32(c2w[0])
    ext = res.extrinsics[0]  # official output is w2c, 3x4 (affine_inverse of a 3x4 keeps the 3x4 shape)
    out[P + "extrinsics_w2c_3x4"] = np32(ext)
    e4 = torch.eye(4)[None].repeat(S, 1, 1)
    e4[:, :3, :] = ext
    out[P + "extrinsics_w2c"] = np32(e4)
    out[P + "intrinsics"] = np32(res.intrinsics[0])

    if not light:
        for k in Recorder.BLOCKS:
            out[P + f"blk{k}"] = st[f"blk{k}"]
        out[P + "embed"] = st["embed"]
        out[P + "blk4_in"] = st["blk4_in"]
        for r, k in zip(rec._rope_wrappers, Recorder.ROPE_BLOCKS):
            assert len(r.calls) == 2, (k, len(r.calls))
            out[P + f"blk{k}_q_norm"] = st[f"blk{k}_q_norm"]  # [B_or_S, heads, n, 64] after qk-norm, before rope
            out[P + f"blk{k}_k_norm"] = st[f"blk{k}_k_norm"]
            out[P + f"blk{k}_q_rope"] = r.calls[0]
            out[P + f"blk{k}_k_rope"] = r.calls[1]
        for i, a in enumerate(rec.norm_calls):
            out[P + f"head_norm{i}"] = a
        names = ["pe_stage0", "pe_stage1", "pe_stage2", "pe_stage3", "pe_main_fused", "pe_aux_last"]
        assert len(rec.head_pe_calls) == len(names), len(rec.head_pe_calls)
        for n, a in zip(names, rec.head_pe_calls):
            if n == "pe_main_fused":
                continue  # [S,32,280,378] is large and derivable from head_out_conv1 + bilinear + uv embed
            out[P + "head_" + n] = a
        for i in range(4):
            out[P + f"head_proj{i}"] = st[f"head_proj{i}"]
            out[P + f"head_resize{i}"] = st[f"head_resize{i}"]
            out[P + f"head_layer{i + 1}_rn"] = st[f"head_layer{i + 1}_rn"]
            out[P + f"head_path_{i + 1}"] = st[f"head_path_{i + 1}"]
            out[P + f"head_aux_path_{i + 1}"] = st[f"head_aux_path_{i + 1}"]
        for k in ("head_out_conv1", "head_main_logits", "head_aux_out_conv1", "head_aux_logits"):
            out[P + k] = st[k]
    return dt, b_idx, ran


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="clone of Depth-Anything-3 at the pinned commit (its src/ goes on sys.path)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    src = Path(args.src).resolve() / "src"
    weights = Path(args.weights)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    stubbed = install_shims()
    sys.path.insert(0, str(src))
    net, info = load_net(weights, weights.parent / "config.json")
    print(f"loaded {info['n_tensors']} tensors, {info['aliased']} aliased, unexpected={info['unexpected']}", flush=True)
    assert next(net.parameters()).dtype == torch.float32 and not net.training
    rec = Recorder(net)

    views = make_views(Path(args.image))
    u8, norm = {}, {}
    for k, im in views.items():
        u8[k], norm[k] = preprocess(im)
        Image.fromarray(u8[k]).save(out_dir / f"input_{k}.png")
    xs = {k: torch.from_numpy(v) for k, v in norm.items()}

    out: dict[str, np.ndarray] = {}
    cases = [
        ("A", ["v1"], "saddle_balanced", False),
        ("B", ["v1", "v2"], "saddle_balanced", False),
        ("C", ["v1", "v2", "v3"], "saddle_balanced", False),
        ("C_first", ["v1", "v2", "v3"], "first", True),
    ]
    summary = []
    results = {}
    for name, view_names, strategy, light in cases:
        x = torch.stack([xs[v] for v in view_names])
        if not light:
            out[f"{name}_input"] = x.numpy().copy()
            out[f"{name}_views"] = np.array(view_names)
        dt, b_idx, ran = run_case(name, x, strategy, rec, net, out, light)
        results[name] = (view_names, b_idx, ran)
        d = out[f"{name}_depth"]
        summary.append(f"{name}: views={view_names} strategy={strategy} b_idx={b_idx} sel_ran={ran} time={dt:.1f}s "
                       f"depth min/max/mean={d.min():.4f}/{d.max():.4f}/{d.mean():.4f} nan={np.isnan(d).any()}")
        print(summary[-1], flush=True)

    # If saddle_balanced picked the first view for C the reorder path would be a no-op; add a permuted-view case that
    # exercises it (D), chosen from the permutations of the three views.
    if results["C"][1] == 0:
        import itertools
        for order in itertools.permutations(["v1", "v2", "v3"]):
            if list(order) == ["v1", "v2", "v3"]:
                continue
            x = torch.stack([xs[v] for v in order])
            out["D_input"] = x.numpy().copy()
            out["D_views"] = np.array(order)
            dt, b_idx, ran = run_case("D", x, "saddle_balanced", rec, net, out, False)
            summary.append(f"D: views={list(order)} b_idx={b_idx} time={dt:.1f}s")
            print(summary[-1], flush=True)
            if b_idx != 0:
                results["D"] = (list(order), b_idx, ran)
                break
        else:
            print("no permutation gave b_idx != 0", flush=True)
            for k in [k for k in out if k.startswith("D_")]:
                del out[k]

    out["meta_commit"] = np.array(COMMIT)
    out["meta_torch"] = np.array(torch.__version__)
    out["meta_hw"] = np.array([H, W], dtype=np.int64)
    out["meta_out_layers"] = np.array([5, 7, 9, 11], dtype=np.int64)
    out["meta_input_mean"] = MEAN
    out["meta_input_std"] = STD
    # One <key>.npy per array (the C# test reads the folder; point HARTSY_DA3_REFERENCE at the README.txt beside them).
    total = 0
    for key, array in out.items():
        np.save(out_dir / f"{key}.npy", array)
        total += array.nbytes
    print(f"wrote {len(out)} .npy files ({total / 1e6:.1f} MB) to {out_dir}", flush=True)

    # README
    lines = [
        f"Depth Anything 3 ({weights.parent.name}) reference dump, fp32 CPU, official code.",
        f"Official repo: github.com/ByteDance-Seed/Depth-Anything-3 @ {COMMIT}",
        f"Weights: {weights.name} sha256={sha256(weights)}; shared-tensor aliases resolved: {info['aliased']}",
        f"torch {torch.__version__}, python {sys.version.split()[0]}, threads={args.threads}, default dtype float32, no autocast",
        f"Shims (script-local sys.modules stubs): {', '.join(stubbed)} (no numerics involved)",
        f"Input size: H={H} W={W} (patch grid 20x27). Views resized with PIL BICUBIC from {Path(args.image).name}; the dump stores",
        "the final tensors: (uint8/255 - mean)/std in float32, mean=[0.485,0.456,0.406] std=[0.229,0.224,0.225], layout [S,3,H,W].",
        "input_v1/v2/v3.png are the resized uint8 views (v1 crop x=200, v2 crop x=300, v3 = crop x=80 mirrored; rows 40..515).",
        "Cases: A = [v1]; B = [v1,v2]; C = [v1,v2,v3] saddle_balanced; C_first = same input as C with ref_view_strategy=first",
        "(C_first has no *_input; use C_input). D (if present) = permuted views so saddle_balanced picks a non-first reference.",
    ]
    for name, (vn, b, ran) in results.items():
        lines.append(f"  {name}: views={vn} b_idx={b} selection_ran={ran}")
    lines += [
        "Order note: when S>=3 the reference view is moved to position 0 after block 2, so blk3..blk11 / blk4_in / blk{4,5}_q|k_*",
        "are in PROCESSED order (<case>_perm[p] = original view index at processed position p). Taps (tap*_feat/_cam), embed, blk0,",
        "blk2, outputs and heads are in ORIGINAL view order. The camera token (replaces the cls slot at block 4) is token 0 for the",
        "reference view and token 1 for the others (processed order).",
        "Key meanings (S views, N=540 patches, h=160 w=216 aux map; widths shown for SMALL, C=384 and taps 768 wide; BASE has C=768 and taps 1536 wide):",
        "  <case>_input [S,3,H,W]; embed [S,541,384] (pos-embed added); blk{0,2,3,4,5,6,11} [S,541,384]; blk4_in [S,541,384]",
        "  blk{4,5}_{q,k}_norm and _{q,k}_rope: after qk-norm / after RoPE, [S,6,541,64] for block 4 (local) and [1,6,S*541,64] for block 5 (global)",
        "  ref_in_cls [S,384] (cls at input of block 3), ref_{sim,sim_score,feat_norm,feat_var,*_norm,balance_score}, b_idx, perm, ref_selection_ran",
        "  tap{0..3}_feat [S,540,768] ([..., :384] local un-normed, [..., 384:] normed), tap{0..3}_cam [S,768] (taps are blocks 5,7,9,11)",
        "  head_norm{0..3} [S,540,768]; head_proj{i}, head_pe_stage{i} (after UV pos-embed), head_resize{i}, head_layer{1..4}_rn, head_path_{1..4}",
        "  (main refinenets), head_aux_path_{1..4}, head_out_conv1 [S,32,160,216], head_main_logits [S,2,280,378],",
        "  head_aux_out_conv1 [S,32,160,216], head_aux_logits [S,7,160,216], head_pe_aux_last",
        "  depth [S,280,378] (exp), depth_conf [S,280,378] (exp+1), ray [S,160,216,6] (linear), ray_conf [S,160,216] (exp+1)",
        "  pose_enc [S,9] = [t(3), quat xyzw(4), fov_h, fov_w]; c2w_3x4 [S,3,4]; extrinsics_w2c_3x4 [S,3,4] (official output shape);",
        "  extrinsics_w2c [S,4,4] (bottom row appended here); intrinsics [S,3,3] (px, for the 280x378 input)",
        "Not in the dump: ray-based pose (use_ray_pose, RANSAC), camera encoder (no extrinsics are fed).",
        "", "Shapes (one <key>.npy each):",
    ]
    for k in sorted(out):
        a = out[k]
        lines.append(f"  {k} {tuple(a.shape)} {a.dtype}")
    (out_dir / "README.txt").write_text("\n".join(lines) + "\n")

    print("\n".join(summary))
    for k in sorted(out):
        a = out[k]
        if a.dtype.kind == "f" and a.size > 1:
            print(f"{k:34s} {str(tuple(a.shape)):22s} min={a.min():.4g} max={a.max():.4g} mean={a.mean():.4g}")
        else:
            print(f"{k:34s} {str(tuple(a.shape)):22s} {a if a.size <= 10 else ''}")


if __name__ == "__main__":
    main()
