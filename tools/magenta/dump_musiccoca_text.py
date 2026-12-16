"""Dumps the MusicCoCa text path from upstream's own code (magenta_rt.musiccoca, LiteRT graphs) for the engine parity
tests: tokenizer ids and paddings, raw text-encoder output, mapper noise and output, L2-normalized embeddings and
quantizer tokens for the upstream golden prompts, plus every intermediate tensor of the text encoder and the quantizer
for one prompt (large; goes to <out>/_ref only).

The model inputs and outputs are captured by wrapping upstream's interpreters, so the dump records exactly what
upstream fed and read. Run with --network none, weights mounted read-only.
"""
import argparse
import datetime
import importlib.util
import json
import os
import sys

sys.path.insert(0, '/opt/magenta-realtime')

import ai_edge_litert  # pylint: disable=g-import-not-at-top
from ai_edge_litert import interpreter as litert_interpreter
from magenta_rt import musiccoca
import numpy as np
from safetensors.numpy import save_file
import sentencepiece

STAGE_PROMPT = 'disco funk'
# Prompts beyond the goldens that probe the front end where SentencePiece ports tend to differ: case folding, extra
# whitespace, punctuation, NFKC, byte fallback, the empty prompt, and one long enough to fill all 128 positions.
EXTRA_PROMPTS = [
    'Lo-Fi  Hip Hop, 90 BPM!',
    '   leading and trailing   ',
    'Caf\u00e9 del Mar \u00f1and\u00fa \uff21\uff22\uff23 \u2460',
    '\u0130stanbul \u1e9e STRASSE',
    '\u65e5\u672c\u306e\u4f1d\u7d71\u97f3\u697d with shakuhachi',
    'synthwave \U0001f3b9\U0001f306',
    '',
    ' '.join(['epic orchestral trailer with soaring strings'] * 40),
    # Python lowercases a word-final capital sigma to final sigma; these pin that and the non-final case.
    '\u039f\u0394\u03a5\u03a3\u03a3\u0395\u03a5\u03a3 \u03a3\u0391\u03a3. \u0391\u03a3\u0391',
    # Only whitespace: normalization leaves nothing, so the graph sees the start id alone.
    ' \t  \n ',
]


class RecordingInterpreter:
  """Forwards to a LiteRT interpreter and keeps the last tensors set and read."""

  def __init__(self, inner):
    self._inner = inner
    self.inputs = {}
    self.outputs = {}

  def set_tensor(self, index, value):
    self.inputs[index] = np.array(value, copy=True)
    return self._inner.set_tensor(index, value)

  def get_tensor(self, index):
    value = self._inner.get_tensor(index)
    self.outputs[index] = np.array(value, copy=True)
    return value

  def __getattr__(self, name):
    return getattr(self._inner, name)


def load_goldens():
  spec = importlib.util.spec_from_file_location('upstream_test_musiccoca',
                                                '/opt/magenta-realtime/tests/test_musiccoca.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module._GOLDEN_TOKENS, module._GOLDEN_TOKENS_MAPPER  # pylint: disable=protected-access


def all_tensors(path, feeds):
  """Runs a graph with every tensor preserved and no default delegate, so intermediates are readable."""
  interp = litert_interpreter.Interpreter(
      model_path=path,
      experimental_op_resolver_type=litert_interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
      experimental_preserve_all_tensors=True)
  interp.allocate_tensors()
  for index, value in feeds.items():
    interp.set_tensor(index, value)
  interp.invoke()
  dump = {}
  names = {}
  for d in interp.get_tensor_details():
    try:
      value = interp.get_tensor(d['index'])
    except ValueError:
      continue
    if value is None or value.dtype == object:
      continue
    key = 't%04d' % d['index']
    dump[key] = np.ascontiguousarray(value)
    names[key] = d['name']
  return dump, names, interp


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--dir', default='/weights/resources/musiccoca')
  parser.add_argument('--out', default='/out')
  args = parser.parse_args()
  ref_dir = os.path.join(args.out, '_ref')
  os.makedirs(ref_dir, exist_ok=True)

  goldens, goldens_mapper = load_goldens()
  prompts = list(goldens.keys()) + EXTRA_PROMPTS
  model = musiccoca.MusicCoCa(resource_dir=args.dir)
  text = RecordingInterpreter(model._text_encoder)  # pylint: disable=protected-access
  mapper = RecordingInterpreter(model._mapper)  # pylint: disable=protected-access
  quantizer = RecordingInterpreter(model._quantizer)  # pylint: disable=protected-access
  model.__dict__['_text_encoder'] = text
  model.__dict__['_mapper'] = mapper
  model.__dict__['_quantizer'] = quantizer

  text_in = {d['dtype']: d['index'] for d in text.get_input_details()}
  text_out = text.get_output_details()[0]['index']
  mapper_in = [d['index'] for d in mapper.get_input_details()]
  mapper_out = mapper.get_output_details()[0]['index']
  q_in = quantizer.get_input_details()[0]['index']

  rows = {k: [] for k in ('ids', 'paddings', 'raw', 'embedding', 'tokens', 'mapper_input', 'mapper_noise',
                          'mapper_output', 'embedding_mapper', 'tokens_mapper', 'quantizer_input',
                          'quantizer_input_mapper', 'sp_ids')}
  results = []
  sp = sentencepiece.SentencePieceProcessor()
  sp.Load(os.path.join(args.dir, 'spm.model'))
  for prompt in prompts:
    emb = model.embed(prompt)
    rows['ids'].append(text.inputs[text_in[np.int32]].reshape(-1))
    rows['paddings'].append(text.inputs[text_in[np.float32]].reshape(-1))
    rows['raw'].append(text.outputs[text_out].reshape(-1))
    rows['embedding'].append(emb)
    tokens = model.tokenize(emb)
    rows['quantizer_input'].append(quantizer.inputs[q_in].reshape(-1))
    rows['tokens'].append(tokens.astype(np.int32))

    emb_m = model.embed(prompt, use_mapper=True, seed=0)
    rows['mapper_input'].append(mapper.inputs[mapper_in[0]].reshape(-1))
    rows['mapper_noise'].append(mapper.inputs[mapper_in[1]].reshape(-1))
    rows['mapper_output'].append(mapper.outputs[mapper_out].reshape(-1))
    rows['embedding_mapper'].append(emb_m)
    tokens_m = model.tokenize(emb_m)
    rows['quantizer_input_mapper'].append(quantizer.inputs[q_in].reshape(-1))
    rows['tokens_mapper'].append(tokens_m.astype(np.int32))

    sp_ids = sp.EncodeAsIds(prompt.lower())
    padded = np.zeros(128, dtype=np.int32)
    padded[:min(len(sp_ids), 128)] = sp_ids[:128]
    rows['sp_ids'].append(padded)
    upstream_ids = rows['ids'][-1]
    entry = {
        'prompt': prompt,
        'ids': [int(x) for x in upstream_ids[:int(np.sum(rows['paddings'][-1] == 0))]],
        'sp_ids': [int(x) for x in sp_ids],
        'tokens': tokens.tolist(),
        'tokens_mapper': tokens_m.tolist(),
    }
    if prompt in goldens:
      entry.update({
          'golden': goldens[prompt],
          'golden_match': tokens.tolist() == goldens[prompt],
          'golden_mapper': goldens_mapper[prompt],
          'golden_mapper_match': tokens_m.tolist() == goldens_mapper[prompt],
      })
    results.append(entry)
    print(repr(prompt[:40]), len(entry['ids']), entry.get('golden_match'), entry.get('golden_mapper_match'), flush=True)

  fixture = {k: np.ascontiguousarray(np.stack(v)) for k, v in rows.items()}
  save_file(fixture, os.path.join(args.out, 'musiccoca_text.safetensors'))

  # Per-stage tensors for one prompt, from separate interpreters that keep every intermediate.
  s = prompts.index(STAGE_PROMPT)
  stage_info = {}
  for label, file, feeds, out_index, upstream in (
      ('text_encoder', 'text_encoder.tflite',
       {text_in[np.int32]: fixture['ids'][s].reshape(1, -1), text_in[np.float32]: fixture['paddings'][s].reshape(1, -1)},
       text_out, fixture['raw'][s]),
      ('mapper', 'mapper.tflite',
       {mapper_in[0]: fixture['mapper_input'][s].reshape(1, -1), mapper_in[1]: fixture['mapper_noise'][s].reshape(1, -1)},
       mapper_out, fixture['mapper_output'][s]),
      ('quantizer', 'pretrained_vector_quantizer.tflite',
       {q_in: fixture['quantizer_input'][s].reshape(1, -1)}, None, fixture['tokens'][s])):
    dump, names, interp = all_tensors(os.path.join(args.dir, file), feeds)
    if out_index is None:
      out_index = interp.get_output_details()[0]['index']
    final = dump['t%04d' % out_index].reshape(-1)
    diff = float(np.max(np.abs(final.astype(np.float64) - upstream.astype(np.float64))))
    save_file(dump, os.path.join(ref_dir, 'musiccoca_%s_tensors.safetensors' % label))
    with open(os.path.join(ref_dir, 'musiccoca_%s_tensor_names.json' % label), 'w') as f:
      json.dump(names, f, indent=0)
    stage_info[label] = {'tensors': len(dump), 'final_max_abs_diff_vs_upstream_interpreter': diff,
                         'resolver': 'BUILTIN_WITHOUT_DEFAULT_DELEGATES, preserve_all_tensors'}
    print(label, len(dump), 'tensors; final vs upstream max abs', diff, flush=True)

  meta = {
      'date': datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'upstream_commit': '2adbefaa4d312f8f795deb201d239560e58370eb',
      'weights_revision': 'd432ee581d834114ee99e1b11cca1b1d91f5b61b',
      'litert_version': getattr(ai_edge_litert, '__version__', 'unknown'),
      'numpy_version': np.__version__,
      'sentencepiece_version': sentencepiece.__version__,
      'reference_interpreter': 'upstream musiccoca._make_interpreter (LiteRT defaults)',
      'stage_prompt': STAGE_PROMPT,
      'stages': stage_info,
      'prompts': results,
  }
  meta['prompt_list'] = prompts
  with open(os.path.join(args.out, 'musiccoca_text.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=1, ensure_ascii=True)


if __name__ == '__main__':
  main()
