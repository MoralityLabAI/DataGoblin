"""Local qualification for the P2RL tail campaign."""
import importlib

import pytest

custody = importlib.import_module('training.p2rl_tail.checkpoint_gate')
torch = pytest.importorskip('torch')
campaign = importlib.import_module('training.p2rl_tail.campaign')
repair = importlib.import_module('training.p2rl_tail.repair')
support = importlib.import_module('training.p2rl_tail.support')
modular = importlib.import_module('training.p2rl_tail.modular')
constrained = importlib.import_module('training.p2rl_tail.constrained')


def test_partitions():
    groups = [set(v) for v in campaign.motifs(260716098).values()]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 81
    a = campaign.dataset('post')
    b = campaign.dataset('iid')
    def roots(d):
        return set(zip(map(tuple, d[0].tolist()), map(tuple, d[1].tolist()), strict=True))
    assert not roots(a) & roots(b)


def test_oracle_and_local_features():
    bits = torch.tensor([[1, 1, 1, 0, 1], [0, 1, 0, 1, 1]])
    ops = torch.tensor([[2, 1, 0, 2], [1, 0, 2, 0]])
    assert campaign.oracle(bits, ops).tolist() == [[0, 1, 0, 1], [1, 0, 1, 1]]
    m = campaign.Policy(True)
    features = m.features(bits, ops, bits[:, 0], 0)
    assert features[:, 7:].count_nonzero() == 0
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in campaign.Policy(False).parameters())


def test_reward_prefix():
    good = torch.tensor([[1, 1, 0, 1], [1, 1, 1, 1]])
    assert campaign.returns(good, 'terminal', None).tolist() == [[0, 0, 0, 0], [1, 1, 1, 1]]
    assert campaign.returns(good, 'prefix', None).tolist() == [[.5, .25, 0, 0], [1, .75, .5, .25]]


def test_gate_oracles():
    _, y = support.gate_batch(torch.arange(12))
    assert y.tolist() == [0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0]
    _, y = modular.table(torch.arange(75))
    for i, value in enumerate(y.tolist()):
        a, b, op = i//15, (i//3)%5, i%3
        assert value == [a+b, a*b, a-b][op]%5
    assert len(repair.gate_ids(campaign.dataset('post')).unique()) == 12


def test_transaction_preserves_protected():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    m = modular.Machine()
    opt = torch.optim.AdamW(m.parameters(), lr=.003)
    _, protected = modular.probe(m)
    g, a = campaign.gen(9), campaign.gen(10)
    for _ in range(8):
        ok, scale, trials = constrained.transaction(m, opt, 'margin_linesearch', g, a, protected)
        assert ok[protected].all()
        assert scale in (0.0, *constrained.SCALES)
        assert 1 <= trials <= len(constrained.SCALES)
        protected |= ok


def test_checkpoint_gate(tmp_path):
    entries = []
    for i in range(3):
        f = tmp_path/f'weights{i}.bin'
        f.write_bytes(bytes([i]))
        entries.append(dict(processed_nonpadding_tokens=i*10, target_positions=i*8,
                            corpus_manifest_sha256='0'*64, training_receipt_sha256='1'*64,
                            files=[dict(path=f.name, sha256=custody.sha256(f))]))
    manifest = dict(schema='p2rl-checkpoints-v1', family='fixture', lineage_id='fixture',
                    architecture_sha256='2'*64, tokenizer_sha256='3'*64,
                    validation_manifest_sha256='4'*64, checkpoints=entries)
    assert custody.verify(manifest, tmp_path)['status'] == 'custody_verified'
    (tmp_path/'weights1.bin').write_bytes(b'changed')
    with pytest.raises(ValueError, match='digest mismatch'):
        custody.verify(manifest, tmp_path)
