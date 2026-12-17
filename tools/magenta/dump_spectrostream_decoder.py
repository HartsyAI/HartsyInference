"""Dumps the SpectroStream decoder (codes to stereo waveform) from upstream's own JAX code for the engine parity tests.

Two modes, both run through magenta_rt.jax.spectrostream with sequence-layers:

  tiny  A small codec with the real structure (two channel groups recombined at block -2, decoder lookahead 1, time
        strides 2 and 1, a frequency stride of 3, shortcuts with and without the 1x1) and random BF16-valued weights,
        biases included. Writes the weights (BF16, upstream key names) and the reference outputs.
  real  The shipped decoder (resources/spectrostream/decoder.safetensors) on the silent tokens and on seeded random
        tokens, 12 RVQ levels as Magenta RT 3 decodes them.

Every output is decoded twice: `step` one token frame at a time, as the streaming system runs it, and `layer` over the
whole sequence. The step output is what the engine reproduces; `layer` shows the two agree after the lookahead
delay (stored for the tiny codec, reported for the real one). `pcm` is the step output through upstream's own _float_samples_to_int16 (gain 0.5), divided by
32768 as the system does. Run with --network none, weights mounted read-only.
"""
import argparse
import json
import sys

sys.path.insert(0, '/opt/magenta-realtime')

import flax.core.meta  # pylint: disable=g-import-not-at-top
import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
from magenta_rt import config as mrt_config
from magenta_rt.jax import spectrostream as ss
from magenta_rt.jax import system as mrt_system
import ml_dtypes
import numpy as np
import safetensors.flax
from safetensors.numpy import save_file
import sequence_layers.jax as sl


def tiny_config(levels):
  """The tiny codec: 48-point STFT (24 bins), 4x time and 12x frequency down, two groups, lookahead 1."""
  return ss.SpectroStream.Config(
      audio_sample_rate=2400.0,
      stft_frame_length=48,
      stft_frame_step=24,
      stft_fft_length=48,
      ratios=((1, 2), (1, 3), (2, 2), (2, 1)),
      mults=(2, 1, 2, 1),
      dilations=None,
      is_resnet=True,
      activation=sl.Elu.Config(),
      causal=True,
      num_bins=24,
      num_channels=4,
      channel_splits=2,
      channel_recombo_block=-2,
      num_features=8,
      encoder_base_conv_depth=4,
      encoder_base_conv_size=7,
      encoder_lookahead=0,
      decoder_base_conv_depth=4,
      decoder_base_conv_size=7,
      decoder_lookahead=1,
      quantizer=ss.ResidualVectorQuantizer.Config(
          num_quantizers=4,
          truncation_level=levels,
          num_embeddings=16,
          embedding_dim=8,
          use_unique_codes=False,
          beta=1.0,
          dynamic_masking=True,
          target_num_quantizers=(1, 2, 3, 4),
          full_quantizer_dropout_rate=0.5,
          full_quantizer_commitment=False,
      ),
  )


def bf16_round(x):
  return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def randomize(params, seed):
  """Every leaf random and BF16-valued: kernels scaled by fan-in, biases and codebooks too, so a misplaced bias shows."""
  rng = np.random.default_rng(seed)
  flat = flaxtu.flatten_dict(params)
  out = {}
  for key, value in flat.items():
    shape = value.shape
    if key[-1] == 'kernel':
      fan_in = int(np.prod(shape[:-1]))
      v = rng.standard_normal(shape) * (1.0 / np.sqrt(fan_in))
    elif key[-1] == 'bias':
      v = rng.standard_normal(shape) * 0.2
    else:
      v = rng.standard_normal(shape) * 0.7
    out[key] = jnp.asarray(bf16_round(v))
  return flaxtu.unflatten_dict(out)


def decode_step(module, variables, codes, chunk):
  """Streams codes [1, T, L] through codes_to_waveform_layer `chunk` token frames per step; returns [1, samples, 2]."""
  layer = lambda m: m.codes_to_waveform_layer
  spec = sl.ShapeDType((codes.shape[2],), jnp.int32)
  state = module.apply(
      variables, method=lambda m: layer(m).get_initial_state(1, spec, training=False))
  step = jax.jit(lambda v, x, s: module.apply(
      v, method=lambda m: layer(m).step(x, s, training=False)))
  outputs = []
  for start in range(0, codes.shape[1], chunk):
    block = codes[:, start:start + chunk]
    x = sl.Sequence(jnp.asarray(block), jnp.ones(block.shape[:2], jnp.bool_))
    y, state = step(variables, x, state)
    outputs.append(np.asarray(y.values))
  return np.concatenate(outputs, axis=1), state


def decode_layer(module, variables, codes):
  x = sl.Sequence(jnp.asarray(codes), jnp.ones(codes.shape[:2], jnp.bool_))
  y = module.apply(variables, method=lambda m: m.codes_to_waveform(x, training=False))
  return np.asarray(y.values)


def to_pcm(wave):
  return np.asarray(mrt_system._float_samples_to_int16(jnp.asarray(wave)), np.float32) / 32768.0  # pylint: disable=protected-access


def state_shapes(state):
  return [[str(leaf.dtype), list(leaf.shape)] for leaf in jax.tree_util.tree_leaves(state)]


def run(module, variables, codes, name, tensors, report):
  wave_step, final_state = decode_step(module, variables, codes, 1)
  wave_chunk, _ = decode_step(module, variables, codes, 3)
  wave_layer = decode_layer(module, variables, codes)
  tensors[f'{name}.codes'] = np.asarray(codes[0], np.int32)
  tensors[f'{name}.wave_step'] = wave_step[0].astype(np.float32)
  if name == 'tiny':  # The real file stays small: the engine compares the step output only.
    tensors[f'{name}.wave_layer'] = wave_layer[0].astype(np.float32)
  tensors[f'{name}.pcm'] = to_pcm(wave_step)[0]
  delay = wave_step.shape[1] - wave_layer.shape[1]
  report[name] = {
      'frames': int(codes.shape[1]),
      'step_samples': int(wave_step.shape[1]),
      'layer_samples': int(wave_layer.shape[1]),
      'lookahead_delay_samples': int(delay),
      'leading_abs_max': float(np.abs(wave_step[0, :delay]).max()) if delay else 0.0,
      'step_vs_layer_max_abs': float(np.abs(wave_step[0, delay:] - wave_layer[0]).max()),
      'step_vs_chunk3_max_abs': float(np.abs(wave_step - wave_chunk).max()),
      'wave_abs_max': float(np.abs(wave_step).max()),
      'final_state': state_shapes(final_state),
  }


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--mode', choices=['tiny', 'real'], required=True)
  parser.add_argument('--out', required=True)
  parser.add_argument('--weights', default='/weights/resources/spectrostream/decoder.safetensors')
  parser.add_argument('--frames', type=int, default=8)
  args = parser.parse_args()

  tensors = {}
  report = {'jax': jax.__version__}
  if args.mode == 'tiny':
    levels = 3
    config = tiny_config(levels)
    module = config.make()
    rng = np.random.default_rng(1234)
    codes = rng.integers(0, 16, size=(1, args.frames, levels)).astype(np.int32)
    x = sl.Sequence(jnp.asarray(codes), jnp.ones(codes.shape[:2], jnp.bool_))
    shapes = module.init(jax.random.PRNGKey(0), method=lambda m: m.codes_to_waveform(x, training=False))
    params = randomize(flax.core.meta.unbox(shapes['params']), 99)
    variables = {'params': params}
    weights = {'/'.join(('params',) + k): jnp.asarray(v, jnp.bfloat16)
               for k, v in flaxtu.flatten_dict(params).items()}
    safetensors.flax.save_file(weights, f'{args.out}/spectrostream_tiny.safetensors',
                               metadata={'source': 'magenta-realtime 2adbefaa, tools/magenta/dump_spectrostream_decoder.py'})
    run(module, variables, codes, 'tiny', tensors, report)
    report['weights'] = {k: list(v.shape) for k, v in weights.items()}
  else:
    config = ss.stft_spectrostream_40ms_generic_48khz_stereo_config(rvq_truncation_level=12)
    module = config.make()
    flat = safetensors.flax.load_file(args.weights)
    variables = flaxtu.unflatten_dict({tuple(k.split('/')): v for k, v in flat.items()})
    silent = np.asarray(mrt_config.SILENT_SPECTROSTREAM_TOKENS[:12], np.int32)
    codes = np.tile(silent[None, None, :], (1, args.frames, 1))
    run(module, variables, codes, 'silent', tensors, report)
    rng = np.random.default_rng(2026)
    codes = rng.integers(0, 1024, size=(1, args.frames, 12)).astype(np.int32)
    run(module, variables, codes, 'random', tensors, report)

  save_file(tensors, f'{args.out}/spectrostream_{args.mode}_reference.safetensors')
  with open(f'{args.out}/spectrostream_{args.mode}_reference.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=1)
  print(json.dumps({k: v if k != 'weights' else len(v) for k, v in report.items()}, indent=1)[:6000])


if __name__ == '__main__':
  main()
