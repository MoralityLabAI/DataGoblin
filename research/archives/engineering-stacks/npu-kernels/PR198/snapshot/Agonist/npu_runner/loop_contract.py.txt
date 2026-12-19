"""DataGoblin native dense-model projection and visit contract (metadata only)."""
import argparse
import json
import math
import struct
from pathlib import Path

CPU_SOURCE = 'cbaf5ea83b5c0b156bcb5b1cd53b65763ff2c382'


def fixed_schedule(physical, start, end, reasoning, answer, block_major=False):
    if not 0 <= start <= end <= physical or not 1 <= reasoning <= 64 or not 0 <= answer <= 16:
        raise ValueError('invalid visit geometry')
    core = tuple(range(start, end))
    visits = tuple(p for p in core for _ in range(reasoning)) if block_major else core * reasoning
    if (physical, start, end) == (14, 1, 11):
        if answer < 1:
            raise ValueError('Aleph requires answer >= 1')
        return (0, *visits, *((11, 12) * answer), 13)
    coda = tuple(range(end, physical))
    return (*range(start), *visits, *(coda * max(1, answer)))


def visits(schedule, physical, shared_kv_by_block=False):
    if not schedule or any(not isinstance(p, int) or not 0 <= p < physical for p in schedule):
        raise ValueError('invalid supplied schedule')
    # The caller owns adaptive policy and cache state. No grouping by physical block.
    return [{'visit': v, 'physical': p, 'weight_key': f'block.{p}',
             'kv_key': p if shared_kv_by_block else v} for v, p in enumerate(schedule)]


def expected_shapes(width, vocab, heads, kv, ff):
    if min(width, vocab, heads, kv, *ff) <= 0 or width % (2*heads) or heads % kv:
        raise ValueError('invalid dense GQA geometry')
    kd = kv * (width // heads)
    shapes = {'embed.weight': (vocab, width), 'norm.weight': (width,)}
    for p, f in enumerate(ff):
        local = {'n1': (width,), 'n2': (width,), 'q': (width, width),
                 'kp': (kd, width), 'v': (kd, width), 'o': (width, width),
                 'gate': (f, width), 'up': (f, width), 'down': (width, f)}
        shapes.update({f'blocks.{p}.{k}.weight': s for k, s in local.items()})
    return shapes


def inspect_checkpoint(path, *, width, vocab, heads, kv, ff):
    """Check the actual native F32 export header; do not read model payloads."""
    with path.open('rb') as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError('short safetensors header')
        size = struct.unpack('<Q', raw)[0]
        if not 2 <= size <= 8*1024*1024:
            raise ValueError('header exceeds inspector limit')
        data = stream.read(size)
        if len(data) != size:
            raise ValueError('short safetensors metadata')
    payload = path.stat().st_size - 8 - size
    header = json.loads(data)
    shapes = expected_shapes(width, vocab, heads, kv, ff)
    if set(header) - {'__metadata__'} != set(shapes):
        raise ValueError('checkpoint tensor names differ from dense native model')
    intervals = []
    for name, shape in shapes.items():
        item = header[name]
        if item['dtype'] != 'F32' or tuple(item['shape']) != shape:
            raise ValueError(f'tensor dtype/shape mismatch: {name}')
        lo, hi = item['data_offsets']
        if not 0 <= lo <= hi <= payload or hi-lo != 4*math.prod(shape):
            raise ValueError(f'invalid data extent: {name}')
        intervals.append((lo, hi))
    last = 0
    for lo, hi in sorted(intervals):
        if lo != last:
            raise ValueError('tensor extents overlap or leave a gap')
        last = hi
    if last != payload:
        raise ValueError('unaccounted checkpoint bytes')
    return {'tensors': len(shapes), 'payload_bytes': payload, 'header_bytes': 8+size,
            'scope': 'metadata only; no checkpoint payload digest or model execution'}


def projection_geometry(width, heads, kv, ff):
    # Concatenation order matches NativeModel::add_dense_block, not state_dict order.
    kd = kv * (width // heads)
    return {'qkv': (width + 2*kd, width, ('q', 'kp', 'v')),
            'o': (width, width, ('o',)), 'gate_up': (2*ff, width, ('gate', 'up')),
            'down': (width, ff, ('down',))}


def dispatch_plan(rows, cols):
    tiles = (rows + 15)//16
    chunks = (cols + 2047)//2048
    options = []
    for rounds in (8, 32, 280):
        calls = ((tiles + 4*rounds - 1)//(4*rounds))*chunks
        options.append({'rounds': rounds, 'calls_per_activation': calls,
                        'logical_stream_weight_bytes': calls*4*rounds*16384})
    # Before hardware timings, prioritize bytes then submissions. Keep the latency
    # candidate separately; choosing it can greatly increase padding traffic.
    chosen = min(options, key=lambda x: (x['logical_stream_weight_bytes'], x['calls_per_activation']))
    fewest = min(options, key=lambda x: (x['calls_per_activation'], x['logical_stream_weight_bytes']))
    return {'rows': rows, 'cols': cols, **chosen, 'fewest_submissions': fewest,
            'packed_weight_bytes': tiles*16*((cols+63)//64)*32, 'options': options}


def plan(width, vocab, heads, kv, ff, schedule, shared_kv=False):
    expected_shapes(width, vocab, heads, kv, ff)
    physical = []
    for p, f in enumerate(ff):
        projections = {name: {**dispatch_plan(rows, cols), 'source_order': order}
                       for name, (rows, cols, order) in projection_geometry(width, heads, kv, f).items()}
        physical.append({'physical': p, 'projections': projections})
    trace = visits(schedule, len(ff), shared_kv)
    counts = [sum(m['calls_per_activation'] for m in physical[v['physical']]['projections'].values()) for v in trace]
    return {'source_pin': CPU_SOURCE, 'physical_blocks': physical, 'logical_visits': trace,
            'kv_cache_count': len(ff) if shared_kv else len(trace),
            'projection_calls_per_token_fixed': sum(counts), 'lm_head': dispatch_plan(vocab, width),
            'scope': 'fixed schedule accounting; host controls attention, adaptive exits, replay and KV'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture', choices=('aleph1b', 'baby3'), default='aleph1b')
    p.add_argument('--width', type=int, default=2048)
    p.add_argument('--vocab', type=int, default=49152)
    p.add_argument('--heads', type=int, default=16)
    p.add_argument('--kv', type=int, default=4)
    p.add_argument('--ff', type=int, default=8960)
    p.add_argument('--reasoning', type=int, default=2)
    p.add_argument('--answer', type=int, default=1)
    p.add_argument('--block-major', action='store_true')
    p.add_argument('--shared-kv', action='store_true')
    p.add_argument('--checkpoint', type=Path)
    a = p.parse_args()
    if a.architecture == 'aleph1b':
        ff = [4*a.width, *([a.ff]*10), *([4*a.width]*3)]
        start, end = 1, 11
    else:
        ff = [a.ff]*3
        start, end = 0, 3
    schedule = fixed_schedule(len(ff), start, end, a.reasoning, a.answer, a.block_major)
    out = plan(a.width, a.vocab, a.heads, a.kv, ff, schedule, a.shared_kv)
    if a.checkpoint:
        out['checkpoint'] = inspect_checkpoint(a.checkpoint, width=a.width, vocab=a.vocab,
                                               heads=a.heads, kv=a.kv, ff=ff)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
