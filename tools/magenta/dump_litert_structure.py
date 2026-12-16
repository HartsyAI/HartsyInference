"""Dumps what LiteRT itself reports about each MusicCoCa .tflite file, as the oracle for the engine's TFLite reader.

Two sources, both from the image's pinned ai-edge-litert:
  * the Interpreter (tensor details and op details of the main subgraph), which is what upstream runs;
  * LiteRT's generated flatbuffer schema module, for every subgraph (the WHILE bodies the Interpreter does not list).
Writes the full listing to <out>/litert_structure_full.json and a compact file (counts plus sha256 of a canonical
listing) to <out>/litert_structure.json. Run with --network none.
"""
import argparse
import hashlib
import importlib
import json
import os

import ai_edge_litert
import numpy as np
from ai_edge_litert.interpreter import Interpreter

FILES = [
    'audio_preprocessor.tflite',
    'music_encoder.tflite',
    'text_encoder.tflite',
    'mapper.tflite',
    'pretrained_vector_quantizer.tflite',
]


def load_schema():
  for name in ('ai_edge_litert.schema_py_generated', 'tflite_runtime.schema_py_generated'):
    try:
      return importlib.import_module(name)
    except ImportError:
      pass
  raise SystemExit('No LiteRT flatbuffer schema module in this image.')


def enum_names(cls):
  return {v: k for k, v in vars(cls).items() if not k.startswith('_') and isinstance(v, int)}


def canonical_listing(tensors):
  """index|name|TYPE|d0,d1,...|buffer_bytes per line; the C# test rebuilds the same text."""
  lines = []
  for t in tensors:
    lines.append('%d|%s|%s|%s|%d' % (t['index'], t['name'], t['type'], ','.join(str(d) for d in t['shape']),
                                     t['buffer_bytes']))
  return '\n'.join(lines) + '\n'


def sha(text):
  return hashlib.sha256(text.encode('utf-8')).hexdigest()


def schema_dump(path, schema):
  data = open(path, 'rb').read()
  model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(data, 0))
  type_names = enum_names(schema.TensorType)
  buffers = []
  for b in model.buffers:
    if b.offset is not None and b.offset > 1:
      buffers.append(int(b.size))
    else:
      buffers.append(0 if b.data is None else len(b.data))
  codes = [max(int(c.deprecatedBuiltinCode), int(c.builtinCode)) for c in model.operatorCodes]
  subgraphs = []
  for s_index, sg in enumerate(model.subgraphs):
    tensors = []
    for i, t in enumerate(sg.tensors):
      tensors.append({
          'index': i,
          'name': t.name.decode('utf-8') if isinstance(t.name, bytes) else (t.name or ''),
          'type': type_names[t.type],
          'shape': [] if t.shape is None else [int(d) for d in t.shape],
          'buffer': int(t.buffer),
          'buffer_bytes': buffers[t.buffer],
      })
    ops = []
    for op in sg.operators:
      ops.append({
          'code': codes[op.opcodeIndex],
          'inputs': [] if op.inputs is None else [int(x) for x in op.inputs],
          'outputs': [] if op.outputs is None else [int(x) for x in op.outputs],
          'options_type': int(op.builtinOptionsType),
      })
    name = sg.name.decode('utf-8') if isinstance(sg.name, bytes) else (sg.name or '')
    subgraphs.append({
        'index': s_index,
        'name': name,
        'inputs': [int(x) for x in sg.inputs],
        'outputs': [int(x) for x in sg.outputs],
        'tensors': tensors,
        'ops': ops,
    })
  return {'version': int(model.version), 'buffer_count': len(model.buffers), 'subgraphs': subgraphs}


def interpreter_dump(path):
  interp = Interpreter(model_path=path)
  details = interp.get_tensor_details()
  ops = interp._get_ops_details()  # pylint: disable=protected-access
  return {
      'tensor_count': len(details),
      'tensors': [{'index': int(d['index']), 'name': d['name'], 'shape': [int(x) for x in d['shape']],
                   'dtype': np.dtype(d['dtype']).name} for d in details],
      'op_names': [o['op_name'] for o in ops],
      'inputs': [{'name': d['name'], 'index': int(d['index']), 'shape': [int(x) for x in d['shape']],
                  'dtype': np.dtype(d['dtype']).name} for d in interp.get_input_details()],
      'outputs': [{'name': d['name'], 'index': int(d['index']), 'shape': [int(x) for x in d['shape']],
                   'dtype': np.dtype(d['dtype']).name} for d in interp.get_output_details()],
      'signatures': interp.get_signature_list(),
  }


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--dir', default='/weights/resources/musiccoca')
  parser.add_argument('--out', default='/out')
  args = parser.parse_args()
  schema = load_schema()
  full = {'litert_version': getattr(ai_edge_litert, '__version__', 'unknown'), 'files': {}}
  compact = {'litert_version': full['litert_version'], 'files': {}}
  for name in FILES:
    path = os.path.join(args.dir, name)
    s = schema_dump(path, schema)
    it = interpreter_dump(path)
    main_sg = s['subgraphs'][0]
    # The interpreter and the schema module must agree on the main subgraph before either is used as the oracle.
    assert it['tensor_count'] == len(main_sg['tensors']), (name, it['tensor_count'], len(main_sg['tensors']))
    for a, b in zip(it['tensors'], main_sg['tensors']):
      assert a['name'] == b['name'] and a['shape'] == b['shape'], (name, a, b)
    assert len(it['op_names']) == len(main_sg['ops']), name
    full['files'][name] = {'schema': s, 'interpreter': it}
    compact['files'][name] = {
        'version': s['version'],
        'buffer_count': s['buffer_count'],
        'subgraphs': [{
            'name': sg['name'],
            'tensor_count': len(sg['tensors']),
            'op_count': len(sg['ops']),
            'inputs': sg['inputs'],
            'outputs': sg['outputs'],
            'constant_count': sum(1 for t in sg['tensors'] if t['buffer_bytes'] > 0),
            'constant_bytes': sum(t['buffer_bytes'] for t in sg['tensors']),
            'listing_sha256': sha(canonical_listing(sg['tensors'])),
            'op_codes_sha256': sha(','.join(str(o['code']) for o in sg['ops'])),
            'while_ops': [[i, o['inputs'], o['outputs']] for i, o in enumerate(sg['ops']) if o['code'] == 119],
        } for sg in s['subgraphs']],
        'interpreter_inputs': it['inputs'],
        'interpreter_outputs': it['outputs'],
        'interpreter_main_tensor_count': it['tensor_count'],
        'interpreter_main_op_count': len(it['op_names']),
    }
    print(name, [(sg['name'], len(sg['tensors']), len(sg['ops'])) for sg in s['subgraphs']])
  with open(os.path.join(args.out, 'litert_structure_full.json'), 'w') as f:
    json.dump(full, f)
  with open(os.path.join(args.out, 'litert_structure.json'), 'w') as f:
    json.dump(compact, f, indent=1)


if __name__ == '__main__':
  main()
