"""Writes the SpectroStream decoder's slice of the Magenta RT 3 generation state (entries 187 to 215 of
models/mrt3_base/mrt3_base_state.safetensors) as names, dtypes and shapes, read from the file header only.

Usage: python -I spectrostream_state_shapes.py <mrt3_base_state.safetensors> <out.json>
The output is tests/HartsyInference.Audio.Tests/Fixtures/Magenta/spectrostream_decoder_state.json.
"""
import json
import struct
import sys

FIRST, LAST = 187, 215


def main():
  with open(sys.argv[1], 'rb') as f:
    size = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(size))
  entries = []
  for i in range(FIRST, LAST + 1):
    info = header['state_%d' % i]
    entries.append({'key': 'state_%d' % i, 'dtype': info['dtype'], 'shape': info['shape']})
  doc = {
      'source': 'models/mrt3_base/mrt3_base_state.safetensors of google/magenta-realtime-3 @ d432ee58, header only',
      'note': "The SpectroStream decoder's slice of the generation state, in upstream order.",
      'entries': entries,
  }
  with open(sys.argv[2], 'w', newline='\n') as f:
    json.dump(doc, f, indent=1)
    f.write('\n')


if __name__ == '__main__':
  main()
