"""Builds a tiny Magenta RT 3 depthformer with upstream's own JAX code (magenta_rt.jax.model.MagentaRTA2A, shrunk) and dumps
it with teacher-forced streaming steps for the engine parity tests.

Every size is shrunk but the structure is upstream's: the two-branch encoder embedding, sink scalars, RoPE, the streaming
cross-attention, distance-aware dropout weights in temporal self-attention, the depth decoder and the logit soft cap. Head
count times head size differs from the model width everywhere, so a transposed projection fails on shape. The windows are
short (encoder 3, temporal self 2, cross 4) so a 9-step run wraps every one of them.

The parameters start from upstream's initialisers, then every leaf is perturbed (sinks, norm scales and biases included)
and rounded to bfloat16 values, and the run uses float32 compute. Every step forces the output tokens, so the depth
logits are teacher-forced and need no sampler. Run with --network none:

  docker run --rm --network none --memory 2g -v <repo>/tools/magenta:/tools:ro -v <out>:/out hartsy-ref:magenta \
      python /tools/dump_depthformer_tiny.py --out /out
"""
import argparse
import dataclasses
import json
import subprocess
import sys

sys.path.insert(0, '/opt/magenta-realtime')

import jax  # pylint: disable=g-import-not-at-top
from jax import numpy as jnp
import flax.linen as nn
import flax.traverse_util as flaxtu
import numpy as np
from safetensors.numpy import save_file
import sequence_layers.jax as sl

from magenta_rt import config as mrt_config
from magenta_rt.jax import depthformer
from magenta_rt.jax import model

STEPS = 9
SEED = 1234

TINY_MUSICCOCA = dataclasses.replace(mrt_config.MUSICCOCA, codebook_size=9, rvq_levels=4, rvq_truncation_level=3,
                                     embedding_size=10)
TINY_INPUT_AUDIO = dataclasses.replace(mrt_config.INPUT_SPECTROSTREAM, codebook_size=9, rvq_truncation_level=2)
TINY_OUTPUT = dataclasses.replace(mrt_config.SPECTROSTREAM, codebook_size=11, rvq_truncation_level=4)


class TinyA2A(model.MagentaRTA2A):
  """MagentaRTA2A with every size shrunk; nothing else changes."""

  encoder_size = mrt_config.ModelSpec(num_layers=2, model_dims=40, hidden_dims=56, num_heads=3, dim_per_head=8,
                                      ffn_use_gated_activation=False)
  decoder_temporal_size = mrt_config.ModelSpec(num_layers=2, model_dims=40, hidden_dims=56, num_heads=3, dim_per_head=8,
                                               ffn_use_gated_activation=False)
  decoder_depth_size = mrt_config.ModelSpec(num_layers=2, model_dims=24, hidden_dims=36, num_heads=2, dim_per_head=8,
                                            ffn_use_gated_activation=False)
  encoder_max_past_horizon = 3
  decoder_temporal_self_attention_max_past_horizon = 2
  decoder_temporal_cross_attention_max_past_horizon = 4
  spectrostream = TINY_OUTPUT

  @property
  def input_configs(self):
    return (
        TINY_MUSICCOCA,
        TINY_INPUT_AUDIO,
        mrt_config.ROLE,
        mrt_config.CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4,
        mrt_config.CFG_CONDITIONING_A2A_AUDIO_0TO2,
        mrt_config.CFG_CONDITIONING_A2A_ROLE_M1TO4,
    )


def bf16_values(x):
  return np.asarray(jnp.asarray(x, jnp.float32).astype(jnp.bfloat16).astype(jnp.float32))


def perturb(params, rng):
  """Moves every leaf off its initial value, so a zero-initialised or unit-initialised tensor still carries signal."""
  flat = flaxtu.flatten_dict(params)
  out = {}
  for path, value in sorted(flat.items()):
    value = np.asarray(value, np.float32)
    name = path[-1]
    if name == 'scale':
      new = 1.0 + 0.3 * rng.standard_normal(value.shape)
    elif name == 'bias':
      new = 0.2 * rng.standard_normal(value.shape)
    elif name == 'sink_scalars':
      new = rng.standard_normal(value.shape)
    elif name == 'embedding':
      new = rng.standard_normal(value.shape)
    else:
      fan_in = value.shape[0]
      new = rng.standard_normal(value.shape) * (1.5 / np.sqrt(fan_in))
    out[path] = bf16_values(new.astype(np.float32))
  return flaxtu.unflatten_dict(out)


def save_bf16(tensors, path):
  """Writes bfloat16-valued float32 arrays as a BF16 safetensors file (their upper halves, which are exact)."""
  header, blobs, offset = {}, [], 0
  for name in sorted(tensors):
    bits = (np.ascontiguousarray(tensors[name]).view(np.uint32) >> 16).astype('<u2').tobytes()
    header[name] = {'dtype': 'BF16', 'shape': list(tensors[name].shape), 'data_offsets': [offset, offset + len(bits)]}
    blobs.append(bits)
    offset += len(bits)
  encoded = json.dumps(header, separators=(',', ':')).encode('utf-8')
  encoded += b' ' * ((8 - len(encoded) % 8) % 8)
  with open(path, 'wb') as f:
    f.write(len(encoded).to_bytes(8, 'little'))
    f.write(encoded)
    for blob in blobs:
      f.write(blob)


def random_frame(exp, rng):
  """One encoder input frame with upstream's offsets applied: data tokens +7, the mask id 6 on some channels, CFG +6."""
  frame = []
  for cfg in exp.input_configs:
    for _ in range(cfg.rvq_truncation_level):
      if cfg.cfg_scale_keys:
        frame.append(int(rng.integers(0, cfg.codebook_size)) + cfg.token_offset)
      elif rng.random() < 0.25:
        frame.append(cfg.num_extra_tokens)
      else:
        frame.append(int(rng.integers(0, cfg.codebook_size)) + cfg.token_offset)
  return frame


def find(tree, key):
  if isinstance(tree, dict):
    if key in tree:
      return tree[key]
    for v in tree.values():
      found = find(v, key)
      if found is not None:
        return found
  return None


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--out', required=True)
  args = parser.parse_args()

  exp = TinyA2A()
  exp.compute_dtype = jnp.float32
  cfg = exp.depthformer_config()
  ed = cfg.make()
  dec = cfg.decoder
  rng = np.random.default_rng(SEED)
  rngs = {'params': jax.random.PRNGKey(42), 'random': jax.random.PRNGKey(0)}
  channels = exp.input_num_channels

  def init_state(module):
    return module.sampler.get_initial_state(1, jax.ShapeDtypeStruct([channels], jnp.int32), training=False,
                                            constants={})

  def step(module, x, state, constants):
    return module.sampler.step(x, state, training=False, constants=constants)

  def first_step(module, x, constants):
    return step(module, x, init_state(module), constants)

  # Upstream's layer-mode encoder path does not run (Encoder has no layer()), so the parameters are created by one step.
  init_constants = {
      'temperature': jnp.array([1.0]),
      'top_k': jnp.array([3]),
      depthformer.FORCED_OUTPUT_CONSTANT: jnp.full((1, dec.num_codebooks), -1, jnp.int32),
  }
  x0 = sl.Sequence.from_values(np.full((1, 1, channels), 6, np.int32))
  variables = ed.init(rngs, x0, init_constants, method=first_step)
  params = perturb(nn.meta.unbox(variables['params']), rng)
  variables = {'params': params}

  state = ed.apply(variables, rngs=rngs, method=init_state)
  frames, forced, temporal_in, temporal_out, logits, samples = [], [], [], [], [], []
  for _ in range(STEPS):
    frame = random_frame(exp, rng)
    tokens = [dec.num_reserved_tokens + q * dec.codebook_size + int(rng.integers(0, dec.codebook_size))
              for q in range(dec.num_codebooks)]
    constants = {
        'temperature': jnp.array([1.0]),
        'top_k': jnp.array([3]),
        depthformer.FORCED_OUTPUT_CONSTANT: jnp.array([tokens], jnp.int32),
    }
    x = sl.Sequence.from_values(np.array(frame, np.int32).reshape(1, 1, -1))
    (y, state), inter = ed.apply(variables, x, state, constants, rngs=rngs, method=step, mutable=['intermediates'])
    d = inter['intermediates']
    frames.append(frame)
    forced.append(tokens)
    temporal_in.append(np.asarray(find(d, 'temporal_inputs')[0]).reshape(-1))
    temporal_out.append(np.asarray(find(d, 'temporal_outputs')[0]).reshape(-1))
    logits.append(np.stack([np.asarray(v).reshape(-1) for v in find(d, 'depth_logits')]))
    samples.append([int(np.asarray(v).reshape(-1)[0]) for v in find(d, 'depth_samples')])
    assert samples[-1] == tokens, (samples[-1], tokens)

  weights = {'params/depthformer/' + '/'.join(k): np.asarray(v, np.float32)
             for k, v in flaxtu.flatten_dict(params).items()}
  save_bf16(weights, f'{args.out}/depthformer_tiny.safetensors')
  save_file({
      'frames': np.array(frames, np.int32),
      'forced': np.array(forced, np.int32),
      'temporal_inputs': np.array(temporal_in, np.float32),
      'temporal_outputs': np.array(temporal_out, np.float32),
      'depth_logits': np.array(logits, np.float32),
  }, f'{args.out}/depthformer_tiny_reference.safetensors')

  upstream = subprocess.run(['git', '-C', '/opt/magenta-realtime', 'rev-parse', 'HEAD'], capture_output=True,
                            text=True, check=False).stdout.strip()
  meta = {
      'upstream': upstream,
      'jax': jax.__version__,
      'steps': STEPS,
      'seed': SEED,
      'channels': channels,
      'musiccoca': dataclasses.asdict(TINY_MUSICCOCA),
      'input_audio': dataclasses.asdict(TINY_INPUT_AUDIO),
      'output': dataclasses.asdict(TINY_OUTPUT),
      'encoder': dataclasses.asdict(TinyA2A.encoder_size),
      'temporal': dataclasses.asdict(TinyA2A.decoder_temporal_size),
      'depth': dataclasses.asdict(TinyA2A.decoder_depth_size),
      'horizons': [TinyA2A.encoder_max_past_horizon, TinyA2A.decoder_temporal_self_attention_max_past_horizon,
                   TinyA2A.decoder_temporal_cross_attention_max_past_horizon],
      'regular_embedder_rows': int(find(params, 'regular_embedder')['embedding'].shape[0]),
      'weights': {k: list(v.shape) for k, v in sorted(weights.items())},
  }
  with open(f'{args.out}/depthformer_tiny.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=1, sort_keys=True)
  print('saved', len(weights), 'tensors;', STEPS, 'steps')


if __name__ == '__main__':
  main()
