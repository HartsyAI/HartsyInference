"""L1b oracle for the Duo cached multi-block rollout on a tiny seeded model with audio rows (HartsyInference, Duo close-out P1).

Runs upstream inclusionAI/Duo's own streaming path, unmodified: `MediaSession` (duo/models/realization/pipelines/streaming.py) with its
prefill, per-block eviction (`window_start` + `KVCache.evict`), denoise (`sample_sequence`, pipelines/inference.py) and commit, over
`DuoTransformer` (modules/model.py) with two transformer blocks, so a committed block's keys and values depend on the history it saw.
Two rollouts share the weights and the Intent rows: the causal release's Euler sampler and the distilled release's consistency re-noise sampler.

Nothing in upstream is patched. Two observers are attached from outside: a forward hook on the model (each call's times, inputs, outputs
and cache groups) and a wrapper on torch.randn that records every seeded draw, so the engine can replay upstream's noise exactly.

The host's diffusers 0.35.1 lacks two names upstream imports at module level and never calls on this path (`apply_lora_scale`, a decorator on
the diffusers forward that DuoTransformer overrides, and `_modeling_parallel`, the context-parallel plan). `shim_diffusers` supplies inert
stand-ins before the import and the fixture records that it did. Run with the full path of a Python that has torch and diffusers, with -I;
--src is a read-only checkout of the pinned commit. Nothing is downloaded.

  python -I duo_l1b_rollout_oracle.py --src <Duo@068e357> --out-dir <dir> --commit <sha>
"""

import argparse
import json
import os
import sys
import types
from types import SimpleNamespace

import torch

BLOCKS = 8
WINDOW_FRAMES = 51  # three 17-frame blocks: the current one and two clean ones, as in the 2026-12 J2 conversation
SHARED = (("assistant_description", 3), ("speech_cue", 2))
BODY_ROWS = (2, 3, 1, 2, 3, 2, 1, 2)
REFERENCE_HW = (2, 4)  # latent grid: two 2x2 patches per latent frame
RUNS = (
    # name, upstream stage, steps, flow shift (the causal and distilled releases' shifts)
    ("euler", "causal", 3, 1.0),
    ("consistency", "cm", 4, 5.0),
)
SEED = 20261208
SAMPLE_ID = "l1b"


def shim_diffusers():
    """Supplies the two diffusers 0.41 names the host's diffusers lacks; returns what was shimmed. Neither runs in this path."""
    shimmed = []
    import diffusers.utils as utils

    if not hasattr(utils, "apply_lora_scale"):
        def apply_lora_scale(_name):
            def wrap(fn):
                return fn
            return wrap

        utils.apply_lora_scale = apply_lora_scale
        shimmed.append("diffusers.utils.apply_lora_scale")
    try:
        import diffusers.models._modeling_parallel  # noqa: F401
    except ModuleNotFoundError:
        module = types.ModuleType("diffusers.models._modeling_parallel")

        class _Plan:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        module.ContextParallelInput = type("ContextParallelInput", (_Plan,), {})
        module.ContextParallelOutput = type("ContextParallelOutput", (_Plan,), {})
        sys.modules["diffusers.models._modeling_parallel"] = module
        shimmed.append("diffusers.models._modeling_parallel")
    return shimmed


def build_model():
    from duo.models.realization.modules.model import DuoTransformer

    torch.manual_seed(7)
    model = DuoTransformer(
        num_attention_heads=2, attention_head_dim=96, hidden_size=8, num_layers=2, num_refiner_layers=1,
        ffn_dim=16, in_channels=24, audio_in_channels=32, patch_size=(1, 2, 2), text_dim=5120, freq_dim=256,
        time_embed_hidden_dim=8, time_embed_dim=6, rope_freq_dim=16, rope_theta=10000.0,
        norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5,
    ).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.05 * torch.randn_like(p))
            else:
                p.copy_(0.2 * torch.randn_like(p))
    return model


def h3_weights(model):
    """The weights under the H3 names MiniMaxH3Transformer loads (the L1 oracle's mapping, per block)."""
    from duo_l1_oracle import fuse_block, h3_name

    state = model.state_dict()
    out = {}
    for name, tensor in state.items():
        if name.startswith("transformer_blocks.") or name.startswith("token_refiner.refiner_blocks."):
            continue
        mapped = h3_name(name)
        if mapped is not None:
            out[mapped] = tensor
    prefixes = [(f"transformer_blocks.{i}", f"blocks.{i}") for i in range(len(model.transformer_blocks))]
    prefixes += [(f"token_refiner.refiner_blocks.{i}", f"token_refiner.blocks.{i}") for i in range(len(model.token_refiner.refiner_blocks))]
    for upstream, h3 in prefixes:
        for key, value in fuse_block(state, upstream).items():
            out[key.replace(upstream, h3, 1)] = value
        for rest in ("norm1.weight", "norm2.weight", "adaln_proj.linear.weight", "adaln_proj.linear.bias"):
            if f"{upstream}.{rest}" in state:
                out[f"{h3}.{rest}"] = state[f"{upstream}.{rest}"]
    return {k: v.detach().float().contiguous() for k, v in out.items()}


def features():
    """Shared description and cue, then one body span per block, as the runtime's text_groups; 5120 wide as prepare_sequence requires."""
    from duo.data.sequence import PROTOCOL

    generator = torch.Generator().manual_seed(SEED + 1)
    groups, cursor = [], 0
    for section, rows in SHARED:
        groups.append(dict(block=-1, section=section, start=cursor, end=cursor + rows))
        cursor += rows
    for block, rows in enumerate(BODY_ROWS):
        groups.append(dict(block=block, section="assistant", start=cursor, end=cursor + rows))
        cursor += rows
    states = 0.02 * torch.randn(cursor, 5120, generator=generator)
    return dict(intent_states=states, text_groups=groups, protocol=PROTOCOL)


class Recorder:
    """Observes the model's forwards and the seeded draws of one rollout."""

    def __init__(self):
        self.calls = []
        self.draws = []

    def hook(self, _module, args, kwargs, output):
        sequence, times = args[0], args[1]
        cache, commit = kwargs.get("cache"), kwargs.get("commit", False)
        (video, audio), new_cache = output
        kind = "prefill" if commit and cache is None else "commit" if commit else "denoise"
        self.calls.append(dict(
            kind=kind,
            times=[float(t) for t in times],
            input_video=sequence.video[0].detach().clone(),
            input_audio=sequence.audio[0].detach().clone(),
            video=video[0].detach().clone(),
            audio=audio[0].detach().clone(),
            history_groups=groups_of(cache),
            groups_after=groups_of(new_cache),
            positions=sequence.positions.detach().clone(),
            tags=sequence.tags.tolist(),
            time_ids=sequence.time_ids.tolist(),
            layout_groups=[plain(g) for g in sequence.groups],
        ))

    def randn(self, original):
        def wrapped(*args, **kwargs):
            value = original(*args, **kwargs)
            if kwargs.get("generator") is not None:
                self.draws.append(value.detach().clone())
            return value
        return wrapped


def plain(group):
    return {k: v for k, v in group.items() if isinstance(v, (int, float, str)) or v is None}


def groups_of(cache):
    return None if cache is None else [plain(g) for g in cache.groups]


def rollout(model, feats, reference, stage, steps, shift, window):
    from duo.models.realization.pipelines.streaming import MediaSession
    from duo.serving.common import clock_block

    args = SimpleNamespace(seed=SEED, sliding_window_size=window, stage=stage, steps=steps, flow_shift=shift, rope="new", max_seq_len=0)
    observations = dict(sample_id=SAMPLE_ID, reference=reference, codec={"mode": "duo_5_17"},
                        blocks=[clock_block(k) for k in range(BLOCKS)])
    session = MediaSession(model, observations, args, "cpu")
    recorder = Recorder()
    handle = model.register_forward_hook(recorder.hook, with_kwargs=True)
    original = torch.randn
    torch.randn = recorder.randn(original)
    blocks = []
    try:
        for k in range(BLOCKS):
            first_call, first_draw = len(recorder.calls), len(recorder.draws)
            _, metrics, _ = session.generate(feats, k)
            calls = recorder.calls[first_call:]
            draws = recorder.draws[first_draw:]
            blocks.append(dict(calls=calls, draws=draws, metrics=metrics, kv_groups=groups_of(session.kv)))
    finally:
        torch.randn = original
        handle.remove()
    return blocks


def rel_rms(a, b):
    return float(((a - b).pow(2).mean() / b.pow(2).mean()).sqrt())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--commit", required=True)
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # the L1 oracle's weight mapping
    sys.path.insert(0, args.src)
    shimmed = shim_diffusers()
    import diffusers

    model = build_model()
    feats = features()
    reference = torch.randn(24, 1, *REFERENCE_HW, generator=torch.Generator().manual_seed(SEED + 2))

    tensors = {f"w.{k}": v for k, v in h3_weights(model).items()}
    tensors["text"] = feats["intent_states"].float().contiguous()
    meta_runs = {}
    sensitivity = {}
    for name, stage, steps, shift in RUNS:
        blocks = rollout(model, feats, reference, stage, steps, shift, WINDOW_FRAMES)
        prefill = blocks[0]["calls"][0]
        assert prefill["kind"] == "prefill"
        tensors.setdefault("reference_rows", prefill["input_video"].float().contiguous())
        run_meta = []
        for k, block in enumerate(blocks):
            calls = [c for c in block["calls"] if c["kind"] != "prefill"]
            denoise = [c for c in calls if c["kind"] == "denoise"]
            commits = [c for c in calls if c["kind"] == "commit"]
            assert len(denoise) == steps and len(commits) == 1, (k, [c["kind"] for c in calls])
            draws = block["draws"]
            expected_draws = 2 if stage == "causal" else 2 * steps
            assert len(draws) == expected_draws, (k, len(draws))
            prefix = f"{name}.b{k}"
            tensors[f"{prefix}.noise_video"] = draws[0][0].contiguous()
            tensors[f"{prefix}.noise_audio"] = draws[1][0].contiguous()
            if stage != "causal":
                tensors[f"{prefix}.renoise_video"] = torch.cat([d[0] for d in draws[2::2]]).contiguous()
                tensors[f"{prefix}.renoise_audio"] = torch.cat([d[0] for d in draws[3::2]]).contiguous()
            for i, call in enumerate(denoise):
                tensors[f"{prefix}.s{i}.pred_video"] = call["video"].contiguous()
                tensors[f"{prefix}.s{i}.pred_audio"] = call["audio"].contiguous()
            tensors[f"{prefix}.clean_video"] = commits[0]["input_video"].contiguous()
            tensors[f"{prefix}.clean_audio"] = commits[0]["input_audio"].contiguous()
            run_meta.append(dict(
                block=k,
                step_times=[c["times"] for c in denoise],
                history_at_denoise=denoise[0]["history_groups"],
                history_at_commit=commits[0]["history_groups"],
                kv_after_commit=block["kv_groups"],
                media_window=block["metrics"]["media_window"],
                cache_rows=block["metrics"]["cache_rows"],
                denoise_layout=dict(groups=denoise[0]["layout_groups"], tags=denoise[0]["tags"], time_ids=denoise[0]["time_ids"],
                                    positions=denoise[0]["positions"].reshape(-1).tolist()),
                commit_layout=dict(groups=commits[0]["layout_groups"], tags=commits[0]["tags"], time_ids=commits[0]["time_ids"],
                                   positions=commits[0]["positions"].reshape(-1).tolist()),
            ))
        meta_runs[name] = dict(stage=stage, steps=steps, shift=shift, window_frames=WINDOW_FRAMES, blocks=run_meta)

        # Sensitivity: the same rollout keeping all history. Past the first eviction its outputs must differ from the windowed run by far more
        # than the test's bound, or the comparison could not see an eviction error.
        full = rollout(model, feats, reference, stage, steps, shift, -1)
        per_block = []
        for k in range(BLOCKS):
            windowed = [c for c in blocks[k]["calls"] if c["kind"] == "commit"][0]["input_video"]
            kept = [c for c in full[k]["calls"] if c["kind"] == "commit"][0]["input_video"]
            per_block.append(rel_rms(kept, windowed))
        sensitivity[name] = dict(clean_video_rel_rms_full_history_vs_window=per_block)

    os.makedirs(args.out_dir, exist_ok=True)
    from safetensors.torch import save_file

    save_file(tensors, os.path.join(args.out_dir, "duo_l1b_rollout.safetensors"))
    meta = dict(
        source="inclusionAI/Duo",
        commit=args.commit,
        oracle="tests/python-reference/duo_l1b_rollout_oracle.py",
        argv=["--src", "<Duo checkout @ commit>", "--out-dir", "<out dir>", "--commit", args.commit],  # paths are local, not recorded
        torch=torch.__version__,
        diffusers=diffusers.__version__,
        diffusers_shimmed=shimmed,
        seed=SEED,
        sample_id=SAMPLE_ID,
        config=dict(hiddenSize=8, numLayers=2, tokenRefinerNumLayers=1, numAttentionHeads=2, attentionHeadDim=96, ffnHiddenSize=16,
                    textDim=5120, videoPatchDim=96, audioDim=32, timeEmbedHiddenSize=8, timeEmbedDim=6, normEps=1e-5, qkNormEps=1e-5,
                    finalNormEps=1e-5, ropeInvFreqLen=16),
        rope="new",
        codec="duo_5_17",
        reference_latent_hw=list(REFERENCE_HW),
        blocks=BLOCKS,
        shared_rows=[rows for _, rows in SHARED],
        body_rows=list(BODY_ROWS),
        text_groups=feats["text_groups"],
        runs=meta_runs,
        sensitivity=sensitivity,
    )
    with open(os.path.join(args.out_dir, "duo_l1b_rollout.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {args.out_dir}: {len(tensors)} tensors; sensitivity {json.dumps(sensitivity)}")


if __name__ == "__main__":
    main()
