"""Per-image timing from a CLI log written with `--set diagnostics.logLevel=Debug`.

usage: python -I step_times.py CLI_LOG        prints one line:  steps=28 denoise_s=… s_per_step=… complete_ms=…  (or steps=0 when absent)

The Flux2 edit pipeline logs `<family> step i/N done in Xms` at Debug (one per step) and `<family> complete in Yms (seed=S)` at Info
(denoise plus VAE decode, not model load or text encode). The vision CLI prints neither at the default Warning level.
s_per_step is the mean of the per-step times; complete_ms is the pipeline wall time."""
import re
import sys

STEP = re.compile(r'step (\d+)/(\d+) done in (\d+)ms')
COMPLETE = re.compile(r'complete in (\d+)ms')
ANSI = re.compile(r'\x1b\[[0-9;]*m')


def parse(text):
    """{'steps': n, 'denoise_s': float, 's_per_step': float, 'complete_ms': int|None} from a log's text.
    A step number seen twice (a second pass over the same log) keeps its last time."""
    per_step = {}
    complete = None
    for line in ANSI.sub('', text).splitlines():
        m = STEP.search(line)
        if m:
            per_step[int(m.group(1))] = int(m.group(3))
            continue
        m = COMPLETE.search(line)
        if m:
            complete = int(m.group(1))
    total_ms = sum(per_step.values())
    n = len(per_step)
    return {'steps': n, 'denoise_s': total_ms / 1000.0, 's_per_step': (total_ms / 1000.0 / n) if n else 0.0,
            'complete_ms': complete}


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(argv[1], encoding='utf-8', errors='replace') as f:
        r = parse(f.read())
    print(f"steps={r['steps']} denoise_s={r['denoise_s']:.2f} s_per_step={r['s_per_step']:.3f} "
          f"complete_ms={r['complete_ms'] if r['complete_ms'] is not None else 'n/a'}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
