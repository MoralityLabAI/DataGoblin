"""Packed stream ordering, full-size matrix geometry and malformed-result tests."""
import json
import os
import random
from pathlib import Path

from q4p16 import DOTS, GROUP, ROWS, K, cpu_runner, dot_chunks
from stream_q4p16 import WORKERS, cpu_stream_runner, iter_batches, stream_dots


def main():
    path = Path(os.environ['DG_Q4P16_LIB'])
    tile = cpu_runner(path)
    rng = random.Random(22016)
    total = 0
    records = []
    for rows, k, rounds in ((17, 64, 8), (513, 2112, 8), (512, 2048, 8),
                            (2048, 8960, 32), (17920, 2048, 280)):
        tiles = (rows + ROWS - 1) // ROWS
        stride = k * ROWS // 2
        weights = rng.randbytes(tiles * stride)
        x = [rng.randrange(-128, 128) for _ in range(k)]
        expected = [dot_chunks(tile, weights[i*stride:(i+1)*stride], x) for i in range(tiles)]
        run = cpu_stream_runner(path, rounds)
        got, calls = stream_dots(run, weights, x, rows, rounds)
        if got != expected:
            raise AssertionError((rows, k, rounds))
        want_calls = ((tiles + WORKERS*rounds-1)//(WORKERS*rounds)) * ((k+K-1)//K)
        if calls != want_calls:
            raise AssertionError('call count mismatch')
        count = tiles * k // GROUP * ROWS
        total += count
        records.append({'rows': rows, 'k': k, 'rounds': rounds, 'calls': calls, 'group_dots': count})
    # Check exact transport ordering on a small hand-constructed input and corruption guards.
    w = bytes([0x12]) * 512 + bytes([0x34]) * 512
    x = [1] * 64
    first, count, groups, packet, act = next(iter_batches(w, x, 17, 8))
    assert (first, count, groups) == (0, 2, 1)
    assert packet[:512] == bytes([0x12])*512 and packet[16384:16896] == bytes([0x34])*512
    assert act[:64] == x and not any(act[64:])
    base = cpu_stream_runner(path, 8)
    good = base(packet, act)
    for index, value in ((0, 122881), (16, 1), (2*DOTS, 1)):
        bad = good.copy()
        bad[index] = value
        try:
            stream_dots(lambda _w, _x, bad=bad: bad, w, x, 17, 8)
        except ValueError:
            pass
        else:
            raise AssertionError('bad result accepted')
    try:
        stream_dots(lambda _w, _x: [], w, x, 17, 8)
    except ValueError:
        pass
    else:
        raise AssertionError('short result accepted')
    print(json.dumps({'backend': 'cpu_stream', 'group_dots': total, 'records': records, 'bad_results_rejected': 4}))


if __name__ == '__main__':
    main()
