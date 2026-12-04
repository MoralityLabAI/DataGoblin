#!/usr/bin/env python3
"""Bounded standard-library reader for UTF-8 JSON arrays and JSONL.

Limit is decoded characters per record, not source bytes or process memory.
Never skip a malformed record or accept a truncated array.
"""
import io, json

DEFAULT_MAX_CHARS = 64 * 1024 * 1024
WS = ' \t\r\n'

def bad_constant(value):
    raise ValueError('nonstandard JSON constant')

DECODER = json.JSONDecoder(parse_constant=bad_constant)


def array_records(text, max_chars=DEFAULT_MAX_CHARS, chunk_chars=64*1024):
    if max_chars < 1 or chunk_chars < 1:
        raise ValueError('invalid streaming bounds')
    buf = ''; pos = 0; eof = False
    def more(n):
        nonlocal buf, pos, eof
        if pos:
            buf = buf[pos:]; pos = 0
        if not eof:
            data = text.read(n)
            if data:
                buf += data
            else:
                eof = True
    def next_nonspace():
        nonlocal pos
        while True:
            while pos < len(buf) and buf[pos] in WS:
                pos += 1
            if pos < len(buf): return buf[pos]
            if eof: return None
            more(chunk_chars)
    if next_nonspace() != '[': raise ValueError('expected JSON array')
    pos += 1
    if next_nonspace() == ']':
        pos += 1
    else:
        while True:
            if next_nonspace() in (None, ']', ','):
                raise ValueError('missing array record')
            # Retain the current record while retrying a partial decode. Grow
            # reads geometrically so a long record is not reparsed per chunk.
            if pos:
                buf = buf[pos:]; pos = 0
            step = chunk_chars
            while True:
                try:
                    value, end = DECODER.raw_decode(buf)
                except json.JSONDecodeError:
                    if eof: raise ValueError('malformed or truncated array record') from None
                else:
                    if end > max_chars: raise ValueError('record exceeds character bound')
                    # A number may extend across a chunk boundary, even when a
                    # prefix has decoded successfully. Require a separator.
                    if end < len(buf) and buf[end] in WS + ',]':
                        pos = end; break
                    if eof: raise ValueError('missing array separator')
                if len(buf) > max_chars:
                    raise ValueError('malformed or oversized array record')
                n = min(step, max_chars + 1 - len(buf))
                if n <= 0: raise ValueError('record exceeds character bound')
                more(n); step = min(step*2, max_chars+1)
            delimiter = next_nonspace()
            if delimiter not in (',', ']'): raise ValueError('missing array separator')
            pos += 1
            yield value
            if delimiter == ']': break
    if next_nonspace() is not None: raise ValueError('trailing content after array')


def records(f, name, max_chars=DEFAULT_MAX_CHARS, chunk_chars=64*1024):
    """Do not close caller-owned binary stream. UTF-8 BOM is allowed."""
    if max_chars < 1: raise ValueError('invalid record character bound')
    text = io.TextIOWrapper(f, encoding='utf-8-sig', errors='strict', newline='')
    try:
        if name.lower().endswith('.jsonl'):
            while True:
                line = text.readline(max_chars+2)
                if not line: break
                line = line.rstrip('\r\n')
                if len(line)>max_chars: raise ValueError('JSONL record exceeds character bound')
                if line.strip(WS): yield DECODER.decode(line)
        else:
            yield from array_records(text,max_chars,chunk_chars)
    finally:
        text.detach()
