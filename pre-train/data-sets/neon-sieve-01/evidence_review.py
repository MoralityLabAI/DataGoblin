"""Stratified 100-item evidence-span panel builder and blinded double-review agreement evaluator."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

from census import signals

AXIS_NAMES = ('state', 'dependency', 'verification', 'repair', 'composition')


def cohen_kappa(ys_a: list[int], ys_b: list[int], labels=(0, 1, 2)) -> float:
    n = len(ys_a)
    if n == 0:
        return 0.0
    p_o = sum(a == b for a, b in zip(ys_a, ys_b, strict=True)) / n
    ca = collections.Counter(ys_a)
    cb = collections.Counter(ys_b)
    p_e = sum((ca[k] / n) * (cb[k] / n) for k in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def weighted_kappa(ys_a: list[int], ys_b: list[int], labels=(0, 1, 2)) -> float:
    n = len(ys_a)
    if n == 0:
        return 0.0
    k_max = max(labels) - min(labels)
    if k_max <= 0:
        return 1.0
    ca = collections.Counter(ys_a)
    cb = collections.Counter(ys_b)
    obs = sum(abs(a - b) / k_max for a, b in zip(ys_a, ys_b, strict=True)) / n
    exp = sum(
        (ca[i] / n) * (cb[j] / n) * (abs(i - j) / k_max)
        for i in labels
        for j in labels
    )
    if exp < 1e-12:
        return 1.0 if obs < 1e-12 else 0.0
    return 1.0 - (obs / exp)


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return num / (dx * dy)


def length_bucket(n_chars: int) -> str:
    if n_chars < 2000:
        return 'short'
    if n_chars < 16000:
        return 'medium'
    return 'long'


def lexical_bucket(score: int) -> str:
    if score <= 3:
        return 'low'
    if score <= 6:
        return 'mid'
    return 'high'


def prepare_stratified_panel(
    norm_dir: Path,
    panel_out: Path,
    meta_out: Path,
    *,
    seed: str,
    target_n: int = 100,
) -> list[dict]:
    """Build a blinded 100-item panel stratified by stratum, ancestry, length, and lexical tier."""
    files = sorted(norm_dir.glob('*.jsonl'))
    buckets: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
    seen_texts = set()

    for fp in files:
        st_name = fp.stem
        with fp.open('r', encoding='utf-8') as handle:
            for line in handle:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get('custody') == 'quarantine':
                    continue
                txt = r.get('text') or ''
                if not isinstance(txt, str) or len(txt.strip()) < 150 or len(txt) > 262144:
                    continue
                th = hashlib.sha256(txt.encode('utf-8')).hexdigest()
                if th in seen_texts:
                    continue
                seen_texts.add(th)
                ax = signals(txt)
                lex = sum(ax)
                lb = length_bucket(len(txt))
                key = (st_name, lexical_bucket(lex), lb)
                sort_h = hashlib.sha256(f'{seed}::{st_name}::{r.get("id")}'.encode()).hexdigest()
                buckets[key].append({
                    'sort_h': sort_h,
                    'source': r['source'],
                    'stratum': st_name,
                    'ancestry': r.get('ancestry', 'unknown'),
                    'custody': r.get('custody', 'unknown'),
                    'rights_status': r.get('rights_status', 'unknown'),
                    'id': str(r.get('id')),
                    'root': str(r.get('root')),
                    'char_len': len(txt),
                    'length_bucket': lb,
                    'lex_axes': list(ax),
                    'lex_score': lex,
                    'text': txt,
                })

    for lst in buckets.values():
        lst.sort(key=lambda x: x['sort_h'])

    # Round-robin across lexical tier, length bucket, and stratum until target_n items selected
    ordered_keys = sorted(buckets, key=lambda k: (k[1], k[2], k[0]))
    picked = []
    idx_map = {k: 0 for k in ordered_keys}
    while len(picked) < target_n:
        progressed = False
        for k in ordered_keys:
            if len(picked) >= target_n:
                break
            i = idx_map[k]
            if i < len(buckets[k]):
                picked.append(buckets[k][i])
                idx_map[k] = i + 1
                progressed = True
        if not progressed:
            break

    panel_out.parent.mkdir(parents=True, exist_ok=True)
    with panel_out.open('w', encoding='utf-8') as fp_blind, meta_out.open('w', encoding='utf-8') as fp_meta:
        for pi, item in enumerate(picked):
            blind = {
                'panel_idx': pi,
                'source': item['source'],
                'stratum': item['stratum'],
                'ancestry': item['ancestry'],
                'id': item['id'],
                'root': item['root'],
                'char_len': item['char_len'],
                'length_bucket': item['length_bucket'],
                'text_excerpt': item['text'][:18000],
                'text_full_len': item['char_len'],
            }
            meta = {k: v for k, v in item.items() if k not in ('text', 'sort_h')}
            meta['panel_idx'] = pi
            meta['text_sha256'] = hashlib.sha256(item['text'].encode('utf-8')).hexdigest()
            fp_blind.write(json.dumps(blind, ensure_ascii=False) + '\n')
            fp_meta.write(json.dumps(meta, ensure_ascii=False) + '\n')
    return picked


def evaluate_agreement(
    panel_blind_path: Path,
    meta_path: Path,
    rater_a_path: Path,
    rater_b_path: Path,
    out_receipt_path: Path,
) -> dict:
    """Verify verbatim evidence spans and compare double-review scores vs lexical proxy."""
    def _load_jsonl(path: Path) -> dict[int, dict]:
        out = {}
        with path.open('r', encoding='utf-8') as handle:
            for ln in handle:
                if ln.strip():
                    row = json.loads(ln)
                    out[row['panel_idx']] = row
        return out

    panel = _load_jsonl(panel_blind_path)
    meta = _load_jsonl(meta_path)
    ra = _load_jsonl(rater_a_path)
    rb = _load_jsonl(rater_b_path)
    if set(panel) != set(meta) or set(panel) != set(ra) or set(panel) != set(rb):
        raise ValueError('Panel/rater index coverage mismatch')

    span_failures = 0
    axis_a: dict[str, list[int]] = {ax: [] for ax in AXIS_NAMES}
    axis_b: dict[str, list[int]] = {ax: [] for ax in AXIS_NAMES}
    axis_lex: dict[str, list[int]] = {ax: [] for ax in AXIS_NAMES}

    ev_totals = []
    lex_totals = []
    char_lens = []
    disagreements = []

    for idx in sorted(panel):
        excerpt = panel[idx]['text_excerpt']
        m = meta[idx]
        a = ra[idx]
        b = rb[idx]
        for _rater_name, rec in (('rater_a', a), ('rater_b', b)):
            spans = rec.get('evidence_spans') or {}
            axes = rec.get('axes') or {}
            for ax in AXIS_NAMES:
                val = int(axes[ax])
                if val not in (0, 1, 2):
                    raise ValueError(f'Invalid score {val} on {idx} {ax}')
                if val > 0:
                    sp = (spans.get(ax) or '').strip()
                    if len(sp) < 8 or sp not in excerpt:
                        span_failures += 1

        for ai, ax in enumerate(AXIS_NAMES):
            axis_a[ax].append(int(a['axes'][ax]))
            axis_b[ax].append(int(b['axes'][ax]))
            axis_lex[ax].append(int(m['lex_axes'][ai]))

        tot_a = sum(int(a['axes'][ax]) for ax in AXIS_NAMES) / 10.0
        tot_b = sum(int(b['axes'][ax]) for ax in AXIS_NAMES) / 10.0
        ev_mean = (tot_a + tot_b) / 2.0
        lex_norm = m['lex_score'] / 10.0
        ev_totals.append(ev_mean)
        lex_totals.append(lex_norm)
        char_lens.append(float(m['char_len']))

        gap = lex_norm - ev_mean
        if abs(gap) >= 0.35 or abs(tot_a - tot_b) >= 0.30:
            disagreements.append({
                'panel_idx': idx,
                'stratum': m['stratum'],
                'ancestry': m['ancestry'],
                'char_len': m['char_len'],
                'lex_score': m['lex_score'],
                'rater_a_total': round(tot_a * 10, 2),
                'rater_b_total': round(tot_b * 10, 2),
                'lex_minus_evidence': round(gap, 3),
                'extraction_ok_a': bool(a.get('extraction_ok', True)),
                'extraction_ok_b': bool(b.get('extraction_ok', True)),
            })

    per_axis = {}
    for ax in AXIS_NAMES:
        ya, yb, yl = axis_a[ax], axis_b[ax], axis_lex[ax]
        ymid = [round((x + y) / 2) for x, y in zip(ya, yb, strict=True)]
        n = len(ya)
        per_axis[ax] = {
            'inter_rater_exact_agreement': round(sum(x == y for x, y in zip(ya, yb, strict=True)) / n, 4),
            'inter_rater_adj1_agreement': round(sum(abs(x - y) <= 1 for x, y in zip(ya, yb, strict=True)) / n, 4),
            'inter_rater_cohen_kappa': round(cohen_kappa(ya, yb), 4),
            'inter_rater_weighted_kappa': round(weighted_kappa(ya, yb), 4),
            'lexical_vs_consensus_exact': round(sum(l_v == m_v for l_v, m_v in zip(yl, ymid, strict=True)) / n, 4),
            'lexical_vs_consensus_kappa': round(weighted_kappa(yl, ymid), 4),
            'lexical_mean': round(sum(yl) / n, 3),
            'evidence_mean': round((sum(ya) + sum(yb)) / (2 * n), 3),
        }

    n = len(ev_totals)
    high_lex_indices = [i for i, x in enumerate(lex_totals) if x >= 0.7]
    high_lex_fp = [i for i in high_lex_indices if ev_totals[i] <= 0.4]

    summary = {
        'schema': 'datagoblin.pretrain.sieve.evidence-agreement.v1',
        'n_items': n,
        'verbatim_span_verification_failures': span_failures,
        'admitted_positions': 0,
        'per_axis': per_axis,
        'aggregate': {
            'lexical_mean_norm': round(sum(lex_totals) / n, 4),
            'evidence_mean_norm': round(sum(ev_totals) / n, 4),
            'mean_proxy_inflation': round(
                sum(l_v - e_v for l_v, e_v in zip(lex_totals, ev_totals, strict=True)) / n, 4
            ),
            'mae_lexical_vs_evidence': round(
                sum(abs(l_v - e_v) for l_v, e_v in zip(lex_totals, ev_totals, strict=True)) / n, 4
            ),
            'pearson_lexical_vs_evidence': round(pearson_r(lex_totals, ev_totals), 4),
            'pearson_rater_a_vs_b': round(
                pearson_r(
                    [sum(ra[i]['axes'][ax] for ax in AXIS_NAMES) / 10.0 for i in sorted(panel)],
                    [sum(rb[i]['axes'][ax] for ax in AXIS_NAMES) / 10.0 for i in sorted(panel)],
                ),
                4,
            ),
            'length_corr_lexical': round(pearson_r([math.log1p(c) for c in char_lens], lex_totals), 4),
            'length_corr_evidence': round(pearson_r([math.log1p(c) for c in char_lens], ev_totals), 4),
            'high_lexical_ge7_count': len(high_lex_indices),
            'high_lexical_false_positive_ev_le4_count': len(high_lex_fp),
            'extraction_malformed_a': sum(not ra[i].get('extraction_ok', True) for i in panel),
            'extraction_malformed_b': sum(not rb[i].get('extraction_ok', True) for i in panel),
        },
        'notable_disagreements': disagreements[:25],
    }
    out_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    out_receipt_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('prepare-panel')
    p1.add_argument('--norm-dir', type=Path, required=True)
    p1.add_argument('--panel-out', type=Path, required=True)
    p1.add_argument('--meta-out', type=Path, required=True)
    p1.add_argument('--seed', default='neon-sieve-01a-20261208')
    p1.add_argument('--n', type=int, default=100)

    p2 = sub.add_parser('evaluate')
    p2.add_argument('--panel-blind', type=Path, required=True)
    p2.add_argument('--meta', type=Path, required=True)
    p2.add_argument('--rater-a', type=Path, required=True)
    p2.add_argument('--rater-b', type=Path, required=True)
    p2.add_argument('--out', type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == 'prepare-panel':
        picked = prepare_stratified_panel(args.norm_dir, args.panel_out, args.meta_out, seed=args.seed, target_n=args.n)
        print(f'Prepared stratified panel of {len(picked)} items.')
    else:
        res = evaluate_agreement(args.panel_blind, args.meta, args.rater_a, args.rater_b, args.out)
        print(json.dumps(res['aggregate'], indent=2))


if __name__ == '__main__':
    main()
