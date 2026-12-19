"""Small R1CS v1 / WTNS v2 export for a CPU-only snarkjs smoke test."""
import argparse
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

from research.spectral_algebra_02 import schedule as s
from research.spectral_algebra_09.r1cs import Circuit, P
from research.spectral_algebra_10.synthesis import SharedCircuit, best, graph_circuit, isolated


def u32(v):
    return struct.pack('<I', v)


def u64(v):
    return struct.pack('<Q', v)


def field(v):
    return (v % P).to_bytes(32, 'little')


def binfile(magic, version, sections):
    return magic + u32(version) + u32(len(sections)) + b''.join(
        u32(i)+u64(len(data))+data for i,data in sections)


def encode(c, w):
    """All output claims public, operand bits private; internal signals follow."""
    if not c.check(w):
        raise ValueError('invalid witness')
    order = [0, *c.claims, *range(1, c.n_inputs+1)]
    used = set(order)
    order += [i for i in range(c.n_wires) if i not in used]
    assert sorted(order) == list(range(c.n_wires))
    rename = {old:new for new,old in enumerate(order)}

    def lc(row):
        terms = defaultdict(int)
        for i,v in row:
            terms[rename[i]] += v
        normalized = [(i,v%P) for i,v in sorted(terms.items()) if v%P]
        return u32(len(normalized))+b''.join(u32(i)+field(v) for i,v in normalized)

    header = u32(32)+P.to_bytes(32,'little')+struct.pack('<IIIIQI', c.n_wires,len(c.claims),0,c.n_inputs,
                                                        c.n_wires,len(c.rows))
    body = b''.join(lc(l) for row in c.rows for l in row)
    mapping = b''.join(u64(i) for i in range(c.n_wires))
    r1cs = binfile(b'r1cs',1,[(1,header),(2,body),(3,mapping)])
    values = [w[i] for i in order]

    def witness(values):
        return binfile(b'wtns',2,[(1,u32(32)+P.to_bytes(32,'little')+u32(len(values))),
                                  (2,b''.join(field(v) for v in values))])

    bad = values.copy()
    bad[1] ^= 1
    return r1cs,witness(values),witness(bad),values[1:1+len(c.claims)]


def sections(data, magic, version):
    """Read back emitted bytes independently of the row encoding path."""
    if data[:4]!=magic or int.from_bytes(data[4:8],'little')!=version:
        raise ValueError('file header')
    n=int.from_bytes(data[8:12],'little')
    offset=12
    result={}
    for _ in range(n):
        if offset+12>len(data):
            raise ValueError('truncated section header')
        sid,size=struct.unpack_from('<IQ',data,offset)
        offset+=12
        if sid in result or offset+size>len(data):
            raise ValueError('invalid section')
        result[sid]=data[offset:offset+size]
        offset+=size
    if offset!=len(data):
        raise ValueError('trailing bytes')
    return result


def check_binary(r1cs, wtns):
    r=sections(r1cs,b'r1cs',1)
    w=sections(wtns,b'wtns',2)
    h=r[1]
    size=int.from_bytes(h[:4],'little')
    prime=int.from_bytes(h[4:4+size],'little')
    nw,no,ni,nprivate,nlabels,nrows=struct.unpack_from('<IIIIQI',h,4+size)
    if size!=32 or prime!=P or len(h)!=64 or no+ni+nprivate>=nw or nlabels!=nw:
        raise ValueError('R1CS dimensions')
    if len(w[1])!=40 or int.from_bytes(w[1][:4],'little')!=size or int.from_bytes(w[1][4:36],'little')!=prime:
        raise ValueError('witness header')
    if int.from_bytes(w[1][36:40],'little')!=nw or len(w[2])!=nw*size or len(r[3])!=8*nw:
        raise ValueError('witness/map dimensions')
    vals=[int.from_bytes(w[2][i:i+size],'little') for i in range(0,len(w[2]),size)]
    if vals[0]!=1 or any(v>=prime for v in vals):
        return False
    pos=0
    ok=True
    for _ in range(nrows):
        row=[]
        for _ in range(3):
            count,=struct.unpack_from('<I',r[2],pos)
            pos+=4
            val=0
            seen=set()
            for _ in range(count):
                i,=struct.unpack_from('<I',r[2],pos)
                pos+=4
                a=int.from_bytes(r[2][pos:pos+size],'little')
                pos+=size
                if i>=nw or i in seen or not 0<a<prime:
                    raise ValueError('invalid term')
                seen.add(i)
                val+=vals[i]*a
            row.append(val%prime)
        ok &= (row[0]*row[1]-row[2])%prime==0
    if pos!=len(r[2]):
        raise ValueError('constraint size mismatch')
    return bool(ok)


def run(out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,builder in [('gf8',lambda arm,cls: isolated(11,arm,cls)),
                         ('gf4_braid',lambda arm,cls: graph_circuit(s.GRAPHS['braid'],7,arm,cls))]:
        for variant in ('schoolbook','rank','optimized'):
            if variant=='optimized':
                c,cases,arm,cls=best(builder)
            else:
                arm,cls=variant,'Circuit'
                c,cases=builder(arm,Circuit)
            # Deterministic nonzero synthetic case with a nonzero output, identical per family.
            inputs,claims=next((a,b) for a,b in reversed(cases) if all(a) and any(b)) if any(all(a) and any(b) for a,b in cases) else next((a,b) for a,b in reversed(cases) if any(b))
            w=c.witness(inputs,claims)
            r1cs,wtns,bad,public=encode(c,w)
            assert check_binary(r1cs,wtns) and not check_binary(r1cs,bad)
            base=out/f'{name}_{variant}'
            files={}
            for ext,data in (('.r1cs',r1cs),('.wtns',wtns),('.bad.wtns',bad)):
                path=base.with_suffix(ext)
                path.write_bytes(data)
                files[path.name]=hashlib.sha256(data).hexdigest()
            assert len(c.rows)+len(c.claims)<256
            rows.append(dict(name=base.name,family=name,variant=variant,arm=arm,compiler=cls,
                             constraints=len(c.rows),wires=c.n_wires,private_inputs=c.n_inputs,
                             input_bits=inputs,public_signals=public,files=files))
    (out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    print(json.dumps(run(parser.parse_args().out),indent=2))
