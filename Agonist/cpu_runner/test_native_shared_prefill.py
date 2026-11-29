"""DG-CERTSTOP-05 native/native parity and accounting; no trained weights."""
import json

import pytest
import torch

from Agonist.cpu_runner import native_backend as nb
from Agonist.cpu_runner.engine import AlephCPU, Config, schedule
from Agonist.cpu_runner.native_shared_prefill import NativeSharedPrompt

DEPTHS=(1,2,4,8,10)


def check(z,ref,atol=2e-5):
    err=float((z-ref).abs().max())
    assert err<=atol, f'logit error {err}'
    assert z.argmax(-1).equal(ref.argmax(-1))
    return err


@pytest.fixture(scope='module')
def weights():
    torch.set_num_threads(1)
    torch.manual_seed(2911)
    return AlephCPU(Config(width=64,vocab=128,heads=4,kv=2,core_ff=128,context=64)).eval().requires_grad_(False)


@pytest.mark.parametrize('dtype',['fp32','bf16','q8','q4'])
@pytest.mark.parametrize('kv_dtype',['fp32','bf16','q8'])
@pytest.mark.parametrize('isa',['scalar','auto'])
def test_shared_depth_branches(weights,dtype,kv_dtype,isa):
    # Native library must be present; never silently skip the new ABI.
    pool=nb.NativePool(2,'os_default')
    nm=nb.NativeModelHandle(weights,dtype=dtype)
    g=torch.Generator().manual_seed(7321)
    errors=[]
    cold_total=0
    try:
        for p in (5,33):
            ids=torch.randint(0,128,(1,p),generator=g)
            with NativeSharedPrompt(nm,pool,ids,64,10,kv_dtype=kv_dtype,isa=isa) as sh:
                assert sh.stats['visits']==p
                previous=0
                cold=0
                for depth in DEPTHS:
                    # Force divergent suffixes, compare on exactly the same history.
                    with_history=[torch.randint(0,128,(1,1),generator=g) for _ in range(3)]
                    sess=nb.NativeSessionHandle(nm,1,64,schedule(depth,1),pool=pool,isa=isa,kv_dtype=kv_dtype)
                    try:
                        before=sh.stats['visits']
                        errors.append(check(sh.open(depth),sess.advance(ids)))
                        assert sh.stats['visits']-before==p*(10*(depth-previous)+3)
                        for token in with_history:
                            errors.append(check(sh.advance(token),sess.advance(token)))
                        assert sh.stats['fed_tokens']==p+3
                        cold+=(p+3)*(10*depth+4)
                        previous=depth
                    finally:
                        sess.close()
                assert cold-sh.stats['visits']==154*p
                assert sh.stats['visits']==sh.stats['prefill_visits']+sh.stats['decode_visits']
                assert sh.stats['prefix_tokens']==p
                cold_total+=cold
        print(json.dumps({
            'dtype': dtype, 'kv_dtype': kv_dtype, 'isa': isa, 'checks': len(errors),
            'max_error': max(errors), 'cold_visits': cold_total,
        }))
    finally:
        nm.close()
        pool.close()


@pytest.mark.parametrize('dtype',['fp32','q4'])
@pytest.mark.parametrize('kv_dtype',['fp32','bf16','q8'])
def test_promote_fixed_history(weights,dtype,kv_dtype):
    pool=nb.NativePool(1,'os_default')
    nm=nb.NativeModelHandle(weights,dtype=dtype)
    g=torch.Generator().manual_seed(9345)
    hist=torch.randint(0,128,(1,12),generator=g)
    try:
        with NativeSharedPrompt(nm,pool,hist,64,10,kv_dtype=kv_dtype,isa='scalar') as sh:
            sh.open(1)
            previous=1
            for d in DEPTHS[1:]:
                for _ in range(3):
                    tok=torch.randint(0,128,(1,1),generator=g)
                    sh.advance(tok)
                    hist=torch.cat((hist,tok),1)
                before=sh.stats['visits']
                z=sh.promote(d)
                assert sh.stats['visits']-before==hist.shape[1]*(10*(d-previous)+3)
                assert sh.stats['prefix_tokens']==hist.shape[1]
                sess=nb.NativeSessionHandle(nm,1,64,schedule(d,1),pool=pool,isa='scalar',kv_dtype=kv_dtype)
                try:
                    # Match the original token-wise arithmetic at prior depths:
                    # fresh full-sequence prefill can have different quantized
                    # activation grouping. Measure separately by precision.
                    ref=sess.advance(hist)
                    # The scalar kernels are row-independent; any rounding
                    # differences remain bounded by this conditional tolerance.
                    check(z,ref,atol=2e-4)
                    tok=torch.randint(0,128,(1,1),generator=g)
                    check(sh.advance(tok),sess.advance(tok),atol=2e-4)
                    hist=torch.cat((hist,tok),1)
                finally:
                    sess.close()
                previous=d
    finally:
        nm.close()
        pool.close()


def test_rejections(weights):
    pool=nb.NativePool(1,'os_default')
    nm=nb.NativeModelHandle(weights,dtype='fp32')
    ids=torch.tensor([[1,2,3]],dtype=torch.long)
    try:
        with pytest.raises(ValueError):
            NativeSharedPrompt(nm,pool,ids,4,2,persistent_cap=1)
        with NativeSharedPrompt(nm,pool,ids,4,2,isa='scalar') as sh:
            with pytest.raises(ValueError):
                sh.advance(torch.tensor([[1]]))
            with pytest.raises(ValueError):
                sh.promote(2)
            sh.open(2)
            before=sh.stats
            with pytest.raises(ValueError):
                sh.open(1)
            with pytest.raises(ValueError):
                sh.open(3)
            with pytest.raises(ValueError):
                sh.advance(torch.tensor([[128]]))
            assert sh.stats==before
            sh.advance(torch.tensor([[4]]))
            with pytest.raises(ValueError):
                sh.advance(torch.tensor([[5]]))
            assert sh.stats['fed_tokens']==4
            sh.open(2)
            assert sh.stats['fed_tokens']==3
        with pytest.raises(RuntimeError):
            sh.open(2)
    finally:
        nm.close()
        pool.close()
