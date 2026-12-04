import pytest
from audit_candidates import signature, audit
from dec_diagnostic import generate


def test_duplicate_copy_invariance():
    a={'prior':'1/2','sources':[{'judgment':1,'reliability':'3/4','copies':1},{'judgment':0,'reliability':'4/5','copies':3}]}
    b={'prior':'1/2','sources':[dict(a['sources'][1],copies=5),dict(a['sources'][0],copies=6)]}
    assert signature('correlated_arbitration',a)==signature('correlated_arbitration',b)
    b['sources'][0]['reliability']='9/10'
    assert signature('correlated_arbitration',a)!=signature('correlated_arbitration',b)


def test_memory_order_and_repetition():
    a={'deliveries':[{'scope':'a','rev':1,'value':2},{'scope':'a','rev':2,'value':3}]}
    b={'deliveries':list(reversed(a['deliveries']))+[a['deliveries'][0]]}
    assert signature('memory_revision',a)==signature('memory_revision',b)


def test_diagnostic_isomorphism():
    a={'predictions':[[0,1],[1,0],[0,0]],'costs':[1,2],'budget':2,'t':0}
    b={'predictions':[[1,0],[1,1],[0,1]],'costs':[2,1],'budget':2,'t':0}
    # swap columns, complement first, reorder hypothesis rows
    b['predictions']=[[1-row[1],row[0]] for row in reversed(a['predictions'])]
    assert signature('robust_diagnosis',a)==signature('robust_diagnosis',b)
    b['t']=1
    assert signature('robust_diagnosis',a)!=signature('robust_diagnosis',b)


def test_fail_closed_and_replay():
    rows,_=generate(4,2)
    kept,receipt=audit(rows)
    assert len(kept)==receipt['input_records']==4
    with pytest.raises(ValueError): audit(rows+rows[:1])
    with pytest.raises(ValueError): audit([dict(rows[0],root_sha256='0'*64)])
    with pytest.raises(ValueError): audit([dict(rows[0],split='public_dev')])
