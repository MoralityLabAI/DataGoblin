import json
from pathlib import Path

from evidence_review import (
    cohen_kappa,
    evaluate_agreement,
    pearson_r,
    prepare_stratified_panel,
    weighted_kappa,
)


def test_kappa_and_agreement(tmp_path: Path):
    assert round(cohen_kappa([0, 1, 2, 1], [0, 1, 2, 1]), 4) == 1.0
    assert round(weighted_kappa([0, 1, 2], [0, 1, 2]), 4) == 1.0
    assert round(pearson_r([0.1, 0.5, 0.9], [0.2, 0.6, 1.0]), 4) == 1.0

    blind_p = tmp_path / 'blind.jsonl'
    meta_p = tmp_path / 'meta.jsonl'
    ra_p = tmp_path / 'ra.jsonl'
    rb_p = tmp_path / 'rb.jsonl'
    out_p = tmp_path / 'receipt.json'

    txt = 'Initial state S0 transitions via step 1 to result S1; assert S1 == expected.'
    blind_p.write_text(json.dumps({
        'panel_idx': 0, 'source': 'src', 'stratum': 'st', 'ancestry': 'organic',
        'id': '0', 'root': 'r0', 'char_len': len(txt), 'length_bucket': 'short', 'text_excerpt': txt,
    }) + '\n', encoding='utf-8')
    meta_p.write_text(json.dumps({
        'panel_idx': 0, 'stratum': 'st', 'ancestry': 'organic',
        'char_len': len(txt), 'lex_axes': [2, 0, 2, 0, 1], 'lex_score': 5,
    }) + '\n', encoding='utf-8')
    r_base = {
        'panel_idx': 0, 'extraction_ok': True,
        'axes': {'state': 2, 'dependency': 0, 'verification': 2, 'repair': 0, 'composition': 1},
        'evidence_spans': {
            'state': 'Initial state S0 transitions',
            'verification': 'assert S1 == expected',
            'composition': 'step 1 to result',
        },
    }
    ra_p.write_text(json.dumps(r_base) + '\n', encoding='utf-8')
    rb_p.write_text(json.dumps(r_base) + '\n', encoding='utf-8')
    res = evaluate_agreement(blind_p, meta_p, ra_p, rb_p, out_p)
    assert res['verbatim_span_verification_failures'] == 0
    assert res['aggregate']['evidence_mean_norm'] == 0.5


def test_prepare_stratified_panel_filters_quarantine(tmp_path: Path):
    norm_dir = tmp_path / 'norm'
    norm_dir.mkdir()
    rows = [
        {
            'source': 's1', 'id': '0', 'root': 'r0', 'ancestry': 'organic',
            'custody': 'train', 'rights_status': 'cleared',
            'text': 'Initial state S0 transitions via step 1. ' * 10,
        },
        {
            'source': 's1', 'id': '1', 'root': 'r1', 'ancestry': 'synthetic',
            'custody': 'train', 'rights_status': 'cleared',
            'text': 'Simple prose paragraph without code or formal state transitions. ' * 8,
        },
        {
            'source': 's1', 'id': '2', 'root': 'r2', 'ancestry': 'organic',
            'custody': 'quarantine', 'rights_status': 'unresolved',
            'text': 'Quarantined holdout overlap document should never be sampled. ' * 8,
        },
    ]
    (norm_dir / 's1.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    blind_out = tmp_path / 'blind.jsonl'
    meta_out = tmp_path / 'meta.jsonl'
    picked = prepare_stratified_panel(norm_dir, blind_out, meta_out, seed='unit-seed', target_n=10)
    assert [p['id'] for p in picked] == ['0', '1'] or sorted(p['id'] for p in picked) == ['0', '1']
    assert len(picked) == 2
