"""Deterministic integer parity against row-major signed weights, no AIE required."""
import json
import os
import random
from pathlib import Path

from q4p16 import GROUP, ROWS, cpu_runner, dot_chunks


def pack(weights, k):
    # Separate fixture encoder from the C kernel: round-trip actual CPU P16 nibble layout.
    packed = bytearray()
    for g in range(k // GROUP):
        for chunk in range(8):
            for row in weights:
                start = 64*g + 8*chunk
                for j in range(4):
                    packed.append((row[start+j]+8) | ((row[start+j+4]+8) << 4))
    return bytes(packed)


def main():
    run = cpu_runner(Path(os.environ['DG_Q4P16_LIB']))
    rng = random.Random(12016)
    checked = 0
    cases = 0
    for k in (64, 512, 2048, 2112, 8192, 8960):
        for mode in range(8):
            if mode < 3:
                weights = [[(-8, 0, 7)[mode]] * k for _ in range(ROWS)]
            else:
                weights = [[rng.randrange(-8, 8) for _ in range(k)] for _ in range(ROWS)]
            if mode in (0, 1, 2):
                x = [(-128, 0, 127)[mode]] * k
            else:
                x = [rng.randrange(-128, 128) for _ in range(k)]
            got = dot_chunks(run, pack(weights, k), x)
            expected = [sum((row[j]+8)*x[j] for j in range(g, g+64))
                        for g in range(0, k, 64) for row in weights]
            if got != expected:
                raise AssertionError((k, mode))
            checked += len(expected)
            cases += 1
    for w, x in ((b'', [0]*64), (bytes(512), [128]*64), (bytes(8), [0])):
        try:
            dot_chunks(run, w, x)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid input accepted')
    print(json.dumps({'backend': 'cpu', 'cases': cases, 'group_dots': checked, 'invalid_rejections': 3}))


if __name__ == '__main__':
    main()
