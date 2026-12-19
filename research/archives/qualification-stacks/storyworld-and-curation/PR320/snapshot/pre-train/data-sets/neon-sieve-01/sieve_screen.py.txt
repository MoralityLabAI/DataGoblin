"""CPU acquisition, normalization, quarantine, overlap, and census runner for NEON-SIEVE-01A."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import json
import re
import time
import unicodedata
from pathlib import Path

from census import census, signals

ALLOWED_LICENSES = frozenset({
    'Public Domain',
    'odc-by',
    'cc-by-4.0',
    'cc-by-sa-4.0',
    'cc-by-sa-3.0',
    'mit',
    'apache-2.0',
    'bsd-3-clause',
    'bsd-2-clause',
    'isc',
    '0bsd',
    'unlicense',
    'cc0-1.0',
})

RX_SECRET = re.compile(
    r'-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----|'
    r'\b(?:sk-[a-z0-9_-]{20,}|hf_[a-z0-9]{18,}|gh[pousr]_[a-z0-9_]{20,}|'
    r'AKIA[0-9A-Z]{16}|xox[baprs]-[0-9a-zA-Z-]{12,})\b',
    re.I,
)
RX_ALL_RIGHTS = re.compile(
    r'(?i)(?:all rights reserved|'
    r'©\s*\d{4}\s+(?:elsevier|springer|taylor\s*&\s*francis|wiley|ieee|acm|nature publishing))'
)


class CountingReader:
    """Wrap a binary stream to account for exact network/disk bytes transferred."""

    def __init__(self, stream):
        self._stream = stream
        self.bytes_read = 0

    def read(self, size=-1):
        data = self._stream.read(size)
        if data:
            self.bytes_read += len(data)
        return data

    def readinto(self, buf):
        data = self._stream.read(len(buf))
        if not data:
            return 0
        n = len(data)
        self.bytes_read += n
        buf[:n] = data
        return n

    def seek(self, offset, whence=0):
        return self._stream.seek(offset, whence)

    def tell(self):
        return self._stream.tell()

    def seekable(self):
        return self._stream.seekable()

    def readable(self):
        return True

    def close(self):
        return self._stream.close()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def words(text: str) -> list[str]:
    return re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())


def doc_window_keys(text: str, k: int = 16, w: int = 16) -> set[str]:
    """Deterministic minimizer keys matching eval_guard window semantics."""
    seq = words(text)
    q = collections.deque()
    out = set()
    last = -1
    for i in range(len(seq) - k + 1):
        h = hashlib.blake2b(' '.join(seq[i : i + k]).encode(), digest_size=16).hexdigest()
        while q and q[-1][1] >= h:
            q.pop()
        q.append((i, h))
        while q and q[0][0] <= i - w:
            q.popleft()
        if i >= w - 1 and q[0][0] != last:
            last = q[0][0]
            out.add(q[0][1])
    if k <= len(seq) < k + w - 1:
        for i in range(len(seq) - k + 1):
            out.add(hashlib.blake2b(' '.join(seq[i : i + k]).encode(), digest_size=16).hexdigest())
    return out


def is_malformed_text(text: str, *, min_chars: int = 120) -> str | None:
    if not isinstance(text, str):
        return 'non_string_text'
    s = text.strip()
    if len(s) < min_chars:
        return 'too_short'
    ctrl = sum(1 for ch in s[:20000] if ord(ch) < 32 and ch not in '\n\r\t')
    if ctrl / max(1, min(len(s), 20000)) > 0.01:
        return 'control_char_corruption'
    repl = s[:20000].count('\ufffd')
    if repl / max(1, min(len(s), 20000)) > 0.02:
        return 'replacement_char_corruption'
    return None


def screen_record(
    *,
    source: str,
    stratum: str,
    revision: str,
    doc_id: str,
    root: str,
    text: str,
    ancestry: str,
    declared_rights: str,
    hold_fps: set[str],
    extra_reject: str | None = None,
    max_chars: int = 262144,
    check_publisher_copyright: bool = False,
) -> tuple[dict, str]:
    """Normalize and classify one document into train vs quarantine with exact rejection reasons."""
    reason = extra_reject
    if reason is None and RX_SECRET.search(text[:200000]):
        reason = 'secret_detected'
    if reason is None:
        mal = is_malformed_text(text)
        if mal is not None:
            reason = mal
    if reason is None and check_publisher_copyright and RX_ALL_RIGHTS.search(text[:6000] + '\n' + text[-3000:]):
        reason = 'publisher_copyright_restriction'
    if reason is None and len(text) > max_chars:
        reason = 'oversize'
    if reason is None and hold_fps and (doc_window_keys(text) & hold_fps):
        reason = 'holdout_overlap'

    rights_status = declared_rights if reason is None else (
        'unresolved' if reason in ('unresolved_rights', 'publisher_copyright_restriction') else declared_rights
    )
    custody = 'train' if (reason is None and rights_status == 'cleared') else 'quarantine'
    if reason is None and rights_status != 'cleared':
        reason = 'unresolved_rights'

    rec = {
        'source': source,
        'stratum': stratum,
        'revision': revision,
        'id': doc_id,
        'root': root,
        'ancestry': ancestry,
        'rights_status': rights_status,
        'custody': custody,
        'quarantine_reason': reason,
        'text': text,
    }
    return rec, (reason or 'cleared')


def hash_order_shards(paths: list[str], seed: str) -> list[str]:
    return sorted(
        paths,
        key=lambda p: hashlib.sha256(f'{seed}::{p}'.encode()).hexdigest(),
    )


def summarize_strata(
    records: list[dict],
    *,
    seed: str,
    limit: int,
    encode,
    tokenizer_sha256: str,
    acquisition_bytes: int,
    elapsed_seconds: float,
) -> dict:
    """Compute census + full quarantine/token summary over normalized records for one stratum."""
    reasons = collections.Counter(r['quarantine_reason'] or 'cleared' for r in records)
    ancestry_counts = collections.Counter(r['ancestry'] for r in records)
    report = census(records, seed=seed, limit=limit, encode=encode)
    report['tokenizer_sha256'] = tokenizer_sha256
    report['seed'] = seed
    report['quarantine_breakdown'] = dict(sorted(reasons.items()))
    report['ancestry_counts'] = dict(sorted(ancestry_counts.items()))
    report['acquisition'] = {
        'bytes_transferred': acquisition_bytes,
        'mib_transferred': round(acquisition_bytes / (1024 * 1024), 3),
        'wall_seconds': round(elapsed_seconds, 2),
        'mib_per_sec': round((acquisition_bytes / (1024 * 1024)) / max(0.01, elapsed_seconds), 3),
    }

    # Also score and count tokens on quarantined rows (kept at admitted_positions=0) for reporting
    q_hist = collections.Counter()
    q_tokens = 0
    q_unique = 0
    q_seen = set()
    for r in records:
        if r['custody'] != 'train':
            t = r.get('text') or ''
            if isinstance(t, str) and t and len(t) <= 262144:
                h = hashlib.sha256(t.encode('utf-8', errors='ignore')).hexdigest()
                if h not in q_seen:
                    q_seen.add(h)
                    q_unique += 1
                    q_hist[str(sum(signals(t)))] += 1
                    if encode is not None:
                        q_tokens += len(encode(t))
    report['quarantined_metrics'] = {
        'unique_docs_scored': q_unique,
        'unique_tokens_unadmitted': q_tokens if encode is not None else None,
        'lexical_score_histogram': dict(sorted(q_hist.items())),
        'admitted_positions': 0,
    }
    return report


def stream_zst_lines(fs, hf_path: str, max_lines: int) -> tuple[list[dict], int]:
    import zstandard as zstd

    rows = []
    with fs.open(hf_path, 'rb') as raw_f:
        cf = CountingReader(raw_f)
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(cf) as reader:
            text_stream = io.TextIOWrapper(reader, encoding='utf-8', errors='replace')
            for line in text_stream:
                if not line.strip():
                    continue
                rows.append(json.loads(line))
                if len(rows) >= max_lines:
                    break
        return rows, cf.bytes_read


def stream_gz_lines(fs, hf_path: str, max_lines: int) -> tuple[list[dict], int]:
    rows = []
    with fs.open(hf_path, 'rb') as raw_f:
        cf = CountingReader(raw_f)
        with gzip.GzipFile(fileobj=cf) as gz:
            text_stream = io.TextIOWrapper(gz, encoding='utf-8', errors='replace')
            for line in text_stream:
                if not line.strip():
                    continue
                rows.append(json.loads(line))
                if len(rows) >= max_lines:
                    break
        return rows, cf.bytes_read


def stream_parquet_rows(fs, hf_path: str, max_rows: int, columns: list[str] | None = None) -> tuple[list[dict], int]:
    import pyarrow.parquet as pq

    rows = []
    with fs.open(hf_path, 'rb') as raw_f:
        cf = CountingReader(raw_f)
        pf = pq.ParquetFile(cf)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=columns)
            for r in tbl.to_pylist():
                rows.append(r)
                if len(rows) >= max_rows:
                    break
            if len(rows) >= max_rows:
                break
        return rows, cf.bytes_read


def extract_rows_for_spec(spec: dict, api, fs, seed: str, hold_fps: set[str]) -> tuple[list[dict], int, float]:
    """Acquire bounded deterministic candidate rows for one source/stratum specification."""
    t0 = time.time()
    source = spec['source']
    stratum = spec['stratum']
    rev = spec['revision']
    subpath = spec.get('subpath')
    target_n = spec.get('scan_limit', 2500)

    items = list(api.list_repo_tree(source, repo_type='dataset', revision=rev, path_in_repo=subpath, recursive=True))
    ext = spec['ext']
    shards = [
        getattr(it, 'path', '')
        for it in items
        if getattr(it, 'size', None) is not None and getattr(it, 'path', '').endswith(ext)
    ]
    if spec.get('path_filter_substr'):
        substrs = spec['path_filter_substr']
        filtered = [p for p in shards if any(sub in p for sub in substrs)]
        if filtered:
            shards = filtered

    ordered_shards = hash_order_shards(shards, f'{seed}::{source}::{stratum}')
    out_records = []
    rows_read = 0
    bytes_tot = 0

    for sh in ordered_shards:
        need = target_n - rows_read
        if need <= 0:
            break
        hf_path = f'datasets/{source}@{rev}/{sh}'
        if ext == '.parquet':
            raw_rows, b_read = stream_parquet_rows(fs, hf_path, need, columns=spec.get('columns'))
        elif ext == '.jsonl.zst':
            raw_rows, b_read = stream_zst_lines(fs, hf_path, need)
        elif ext == '.json.gz':
            raw_rows, b_read = stream_gz_lines(fs, hf_path, need)
        else:
            raise ValueError(f'Unsupported extension: {ext}')
        bytes_tot += b_read
        rows_read += len(raw_rows)

        for idx, rr in enumerate(raw_rows):
            if spec['adapter'] == 'finephrase_paired':
                orig_text = rr.get('text') or ''
                pid = str(rr.get('id') or f'{sh}#{idx}')
                rec_o, _ = screen_record(
                    source=source,
                    stratum='finephrase_organic_parent',
                    revision=rev,
                    doc_id=f'{pid}::organic',
                    root=pid,
                    text=orig_text,
                    ancestry='organic',
                    declared_rights='cleared',
                    hold_fps=hold_fps,
                )
                out_records.append(rec_o)
                res_list = rr.get('rollout_results') or []
                syn_text = ''
                if isinstance(res_list, list) and res_list and isinstance(res_list[0], dict):
                    syn_text = res_list[0].get('text') or ''
                rec_s, _ = screen_record(
                    source=source,
                    stratum=stratum,
                    revision=rev,
                    doc_id=f'{pid}::{stratum}',
                    root=pid,
                    text=syn_text,
                    ancestry='synthetic',
                    declared_rights='cleared',
                    hold_fps=hold_fps,
                )
                out_records.append(rec_s)
            else:
                rec = normalize_generic_row(spec, sh, idx, rr, hold_fps)
                out_records.append(rec)
    return out_records, bytes_tot, time.time() - t0


def has_true_span(md: dict, key: str) -> bool:
    spans = md.get(key)
    if not isinstance(spans, list):
        return False
    return any(isinstance(sp, list) and len(sp) >= 3 and sp[2] is True for sp in spans)


def normalize_generic_row(spec: dict, sh: str, idx: int, rr: dict, hold_fps: set[str]) -> dict:
    source = spec['source']
    stratum = spec['stratum']
    rev = spec['revision']
    text = rr.get('text') or ''
    md = rr.get('metadata') if isinstance(rr.get('metadata'), dict) else {}
    raw_id = str(rr.get('id') or f'{sh}#{idx}')
    root = str(rr.get('id') or rr.get('url') or f'{source}:{sh}#{idx}')
    extra_reject = None
    declared_rights = spec['declared_rights']

    if spec['adapter'] == 'finepdfs_edu':
        if rr.get('is_truncated'):
            extra_reject = 'truncated_ocr'
        elif rr.get('full_doc_lid') != 'eng_Latn':
            extra_reject = 'non_english_lid'
        root = str(rr.get('url') or rr.get('file_path') or raw_id)
    elif spec['adapter'] == 'longmino':
        pii_keys = (
            'google_gemma-3-12b-it_contains_pii',
            'google_gemma-3-12b-it_contains_pii_financial_info',
            'google_gemma-3-12b-it_contains_pii_government_id',
            'google_gemma-3-12b-it_contains_pii_login_info',
            'google_gemma-3-12b-it_contains_identifier_phone_number',
            'google_gemma-3-12b-it_contains_identifier_with_address',
        )
        if any(has_true_span(md, k) for k in pii_keys):
            extra_reject = 'pii_classifier_flagged'
        root = str(md.get('Source-Url') or raw_id)
    elif spec['adapter'] == 'common_pile_lic':
        lics = []
        if md.get('license'):
            lics.append(str(md['license']).lower())
        if md.get('oa_license'):
            lics.append(str(md['oa_license']).lower())
        if md.get('all_licenses'):
            lics.extend(str(x).lower() for x in md['all_licenses'])
        if not lics:
            extra_reject = 'missing_doc_license'
        elif any('nc' in x or 'nd' in x or 'proprietary' in x for x in lics) and not any(
            x in {'ccby', 'ccbysa', 'cc0', 'pd', 'mit', 'bsd', 'apache-2.0'} for x in lics
        ):
            extra_reject = 'restrictive_or_noncommercial_license'
        root = str(md.get('blob_id') or md.get('book_url') or md.get('url') or md.get('oa_url') or raw_id)
    elif spec['adapter'] == 'proof_pile_2':
        meta_obj = {}
        if isinstance(rr.get('meta'), str):
            try:
                meta_obj = json.loads(rr['meta'])
            except json.JSONDecodeError:
                meta_obj = {}
        elif isinstance(rr.get('meta'), dict):
            meta_obj = rr['meta']
        root = str(meta_obj.get('hexsha') or meta_obj.get('url') or raw_id)
        declared_rights = 'unresolved'
        extra_reject = 'unresolved_rights'
    elif spec['adapter'] == 'demix':
        ds_name = str(rr.get('dataset_name') or 'unknown')
        raw_id = f'{ds_name}::{sh}#{idx}'
        root = f'demix:{ds_name}:{hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]}'
        # DeMix repackages upstream corpora without per-doc source URI/license lineage
        declared_rights = 'unresolved'
        extra_reject = f'unresolved_demix_component:{ds_name}'

    rec, _ = screen_record(
        source=source,
        stratum=stratum,
        revision=rev,
        doc_id=raw_id,
        root=root,
        text=text,
        ancestry=spec['ancestry'],
        declared_rights=declared_rights,
        hold_fps=hold_fps,
        extra_reject=extra_reject,
        check_publisher_copyright=bool(spec.get('check_copyright', False)),
    )
    if spec['adapter'] == 'demix':
        rec['demix_component'] = str(rr.get('dataset_name') or 'unknown')
    return rec


def run_all(
    *,
    private_dir: Path,
    out_dir: Path,
    seed: str,
    tokenizer_path: Path,
    tokenizer_sha256: str,
    holdout_path: Path,
    hf_token: str,
    limit: int = 2000,
    reacquire_only: set[str] | None = None,
):
    from huggingface_hub import HfApi, HfFileSystem
    from tokenizers import Tokenizer

    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != tokenizer_sha256:
        raise ValueError('Tokenizer digest mismatch')
    tok = Tokenizer.from_file(str(tokenizer_path))

    def encode(txt: str) -> list[int]:
        return tok.encode(txt, add_special_tokens=False).ids

    hold_fps: set[str] = set()
    for line in holdout_path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            t = json.loads(line).get('text', '')
            if t:
                hold_fps |= doc_window_keys(t)

    api = HfApi(token=hf_token)
    fs = HfFileSystem(token=hf_token)

    inv = json.loads((private_dir / 'source_inventory.json').read_text(encoding='utf-8'))
    by_src = {s['source']: s for s in inv['sources']}
    by_cp = {s['source']: s for s in inv['common_pile_subsets']}

    # Define deterministic accessible strata specs across Priority 1..3
    specs = [
        {
            'source': 'HuggingFaceFW/finephrase',
            'stratum': 'finephrase_faq_pair',
            'revision': by_src['HuggingFaceFW/finephrase']['revision'],
            'subpath': 'faq',
            'ext': '.parquet',
            'columns': ['text', 'id', 'rollout_results'],
            'adapter': 'finephrase_paired',
            'ancestry': 'paired_organic_synthetic',
            'declared_rights': 'cleared',
            'scan_limit': 650,
        },
        {
            'source': 'HuggingFaceFW/finephrase',
            'stratum': 'finephrase_math_pair',
            'revision': by_src['HuggingFaceFW/finephrase']['revision'],
            'subpath': 'math',
            'ext': '.parquet',
            'columns': ['text', 'id', 'rollout_results'],
            'adapter': 'finephrase_paired',
            'ancestry': 'paired_organic_synthetic',
            'declared_rights': 'cleared',
            'scan_limit': 650,
        },
        {
            'source': 'HuggingFaceFW/finephrase',
            'stratum': 'finephrase_table_pair',
            'revision': by_src['HuggingFaceFW/finephrase']['revision'],
            'subpath': 'table',
            'ext': '.parquet',
            'columns': ['text', 'id', 'rollout_results'],
            'adapter': 'finephrase_paired',
            'ancestry': 'paired_organic_synthetic',
            'declared_rights': 'cleared',
            'scan_limit': 650,
        },
        {
            'source': 'HuggingFaceFW/finephrase',
            'stratum': 'finephrase_tutorial_pair',
            'revision': by_src['HuggingFaceFW/finephrase']['revision'],
            'subpath': 'tutorial',
            'ext': '.parquet',
            'columns': ['text', 'id', 'rollout_results'],
            'adapter': 'finephrase_paired',
            'ancestry': 'paired_organic_synthetic',
            'declared_rights': 'cleared',
            'scan_limit': 650,
        },
        {
            'source': 'allenai/dolma3_dolmino_pool',
            'stratum': 'dolmino_math_meta_reasoning',
            'revision': by_src['allenai/dolma3_dolmino_pool']['revision'],
            'subpath': 'data/math-meta-reasoning',
            'ext': '.jsonl.zst',
            'adapter': 'generic',
            'ancestry': 'synthetic',
            'declared_rights': 'cleared',
            'scan_limit': 2200,
        },
        {
            'source': 'allenai/dolma3_dolmino_pool',
            'stratum': 'dolmino_code_meta_reasoning',
            'revision': by_src['allenai/dolma3_dolmino_pool']['revision'],
            'subpath': 'data/code-meta-reasoning',
            'ext': '.jsonl.zst',
            'adapter': 'generic',
            'ancestry': 'synthetic',
            'declared_rights': 'cleared',
            'scan_limit': 2200,
        },
        {
            'source': 'allenai/dolma3_dolmino_pool',
            'stratum': 'dolmino_program_verifiable',
            'revision': by_src['allenai/dolma3_dolmino_pool']['revision'],
            'subpath': 'data/program_verifiable',
            'ext': '.jsonl.zst',
            'adapter': 'generic',
            'ancestry': 'synthetic',
            'declared_rights': 'cleared',
            'scan_limit': 2200,
        },
        {
            'source': 'allenai/dolma3_dolmino_pool',
            'stratum': 'dolmino_organic_code_cc',
            'revision': by_src['allenai/dolma3_dolmino_pool']['revision'],
            'subpath': 'data/common_crawl-high-quality_19_software_development',
            'ext': '.jsonl.zst',
            'adapter': 'generic',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 2300,
        },
        {
            'source': 'allenai/dolma3_longmino_pool',
            'stratum': 'longmino_science_pdfs_8k_32k',
            'revision': by_src['allenai/dolma3_longmino_pool']['revision'],
            'subpath': 'data/olmocr_science_pdfs-science_math_and_technology-2e13',
            'ext': '.jsonl.zst',
            'adapter': 'longmino',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'check_copyright': True,
            'scan_limit': 2400,
        },
        {
            'source': 'common-pile/stackv2_edu_filtered',
            'stratum': 'common_pile_stackv2_edu',
            'revision': by_cp['common-pile/stackv2_edu_filtered']['revision'],
            'subpath': None,
            'ext': '.json.gz',
            'adapter': 'common_pile_lic',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 2300,
        },
        {
            'source': 'common-pile/stackexchange_filtered',
            'stratum': 'common_pile_stackexchange',
            'revision': by_cp['common-pile/stackexchange_filtered']['revision'],
            'subpath': None,
            'ext': '.json.gz',
            'adapter': 'common_pile_lic',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 2300,
        },
        {
            'source': 'common-pile/libretexts_filtered',
            'stratum': 'common_pile_libretexts',
            'revision': by_cp['common-pile/libretexts_filtered']['revision'],
            'subpath': None,
            'ext': '.json.gz',
            'adapter': 'common_pile_lic',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 2300,
        },
        {
            'source': 'common-pile/peS2o_filtered',
            'stratum': 'common_pile_pes2o',
            'revision': by_cp['common-pile/peS2o_filtered']['revision'],
            'subpath': None,
            'ext': '.json.gz',
            'adapter': 'common_pile_lic',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 2300,
        },
        {
            'source': 'HuggingFaceTB/finemath',
            'stratum': 'finemath_4plus',
            'revision': by_src['HuggingFaceTB/finemath']['revision'],
            'subpath': 'finemath-4plus',
            'ext': '.parquet',
            'columns': ['text', 'url', 'warc_filename'],
            'adapter': 'generic',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 2300,
        },
        {
            'source': 'HuggingFaceTB/finemath',
            'stratum': 'finemath_3plus',
            'revision': by_src['HuggingFaceTB/finemath']['revision'],
            'subpath': 'finemath-3plus',
            'ext': '.parquet',
            'columns': ['text', 'url', 'warc_filename'],
            'adapter': 'generic',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 2300,
        },
        {
            'source': 'mlfoundations/dclm-baseline-1.0-parquet',
            'stratum': 'dclm_baseline',
            'revision': by_src['mlfoundations/dclm-baseline-1.0-parquet']['revision'],
            'subpath': (
                'filtered/OH_eli5_vs_rw_v2_bigram_200k_train/'
                'fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/'
                'processed_data/global-shard_01_of_10'
            ),
            'ext': '.parquet',
            'columns': ['text', 'id', 'url'],
            'adapter': 'generic',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 2300,
        },
        {
            'source': 'HuggingFaceFW/fineweb-edu',
            'stratum': 'fineweb_edu_10bt',
            'revision': by_src['HuggingFaceFW/fineweb-edu']['revision'],
            'subpath': 'sample/10BT',
            'ext': '.parquet',
            'columns': ['text', 'id', 'url'],
            'adapter': 'generic',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 2300,
        },
        {
            'source': 'HuggingFaceFW/finepdfs-edu',
            'stratum': 'finepdfs_edu_eng',
            'revision': by_src['HuggingFaceFW/finepdfs-edu']['revision'],
            'subpath': 'data/eng_Latn/train',
            'ext': '.parquet',
            'columns': ['text', 'id', 'url', 'file_path', 'full_doc_lid', 'is_truncated'],
            'adapter': 'finepdfs_edu',
            'ancestry': 'organic',
            'declared_rights': 'cleared',
            'scan_limit': 4000,
        },
        {
            'source': 'EleutherAI/proof-pile-2',
            'stratum': 'proof_pile_2_algebraic_stack',
            'revision': by_src['EleutherAI/proof-pile-2']['revision'],
            'subpath': 'algebraic-stack/train',
            'ext': '.jsonl.zst',
            'adapter': 'proof_pile_2',
            'ancestry': 'organic',
            'declared_rights': 'unresolved',
            'scan_limit': 1200,
        },
        {
            'source': 'EleutherAI/proof-pile-2',
            'stratum': 'proof_pile_2_open_web_math',
            'revision': by_src['EleutherAI/proof-pile-2']['revision'],
            'subpath': 'open-web-math/train',
            'ext': '.jsonl.zst',
            'adapter': 'proof_pile_2',
            'ancestry': 'organic',
            'declared_rights': 'unresolved',
            'scan_limit': 1200,
        },
        {
            'source': 'lucius1022/DeMix_Corpora',
            'stratum': 'demix_corpora_pool',
            'revision': '82a2effc58eb79bec691280a4e4fc50be0968b1e',
            'subpath': 'pure_dataset/code/high',
            'ext': '.parquet',
            'columns': ['text', 'dataset_name'],
            'adapter': 'demix',
            'ancestry': 'mixed_third_party',
            'declared_rights': 'unresolved',
            'scan_limit': 800,
        },
        {
            'source': 'lucius1022/DeMix_Corpora',
            'stratum': 'demix_corpora_pool',
            'revision': '82a2effc58eb79bec691280a4e4fc50be0968b1e',
            'subpath': 'pure_dataset/general/high',
            'ext': '.parquet',
            'columns': ['text', 'dataset_name'],
            'adapter': 'demix',
            'ancestry': 'mixed_third_party',
            'declared_rights': 'unresolved',
            'scan_limit': 800,
        },
        {
            'source': 'lucius1022/DeMix_Corpora',
            'stratum': 'demix_corpora_pool',
            'revision': '82a2effc58eb79bec691280a4e4fc50be0968b1e',
            'subpath': 'pure_dataset/math/high',
            'ext': '.parquet',
            'columns': ['text', 'dataset_name'],
            'adapter': 'demix',
            'ancestry': 'mixed_third_party',
            'declared_rights': 'unresolved',
            'scan_limit': 800,
        },
    ]

    norm_dir = private_dir / 'normalized'
    norm_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group records by reporting stratum (splitting FinePhrase organic vs synthetic separately!)
    by_stratum_recs: dict[str, list[dict]] = collections.defaultdict(list)
    by_stratum_cost: dict[str, tuple[int, float]] = collections.defaultdict(lambda: (0, 0.0))

    # Load already-normalized 655 PEPs first
    with (norm_dir / 'common_pile_peps.jsonl').open('r', encoding='utf-8') as handle:
        pep_recs = [json.loads(line) for line in handle if line.strip()]
    for r in pep_recs:
        r.setdefault('stratum', 'common_pile_peps')
        r.setdefault('quarantine_reason', 'holdout_overlap' if r['custody'] != 'train' else None)
    by_stratum_recs['common_pile_peps'] = pep_recs
    by_stratum_cost['common_pile_peps'] = (3723467, 3.24)

    prior_summary_p = out_dir / 'source_census_summary.json'
    prior_strata = {}
    if reacquire_only and prior_summary_p.exists():
        prior_strata = json.loads(prior_summary_p.read_text(encoding='utf-8')).get('strata', {})
        for fp in sorted(norm_dir.glob('*.jsonl')):
            st = fp.stem
            if st == 'common_pile_peps' or st in reacquire_only:
                continue
            with fp.open('r', encoding='utf-8') as handle:
                by_stratum_recs[st] = [json.loads(line) for line in handle if line.strip()]
            acq = prior_strata.get(st, {}).get('acquisition', {})
            by_stratum_cost[st] = (int(acq.get('bytes_transferred', 0)), float(acq.get('wall_seconds', 0.0)))

    for sp in specs:
        if reacquire_only and sp['stratum'] not in reacquire_only:
            continue
        print(f'Acquiring {sp["source"]} :: {sp["stratum"]} ({sp["subpath"]}) ...', flush=True)
        recs, nbytes, dt = extract_rows_for_spec(sp, api, fs, seed, hold_fps)
        if sp['adapter'] == 'finephrase_paired':
            org = [r for r in recs if r['ancestry'] == 'organic']
            syn = [r for r in recs if r['ancestry'] == 'synthetic']
            by_stratum_recs['finephrase_organic_parent'].extend(org)
            by_stratum_recs[sp['stratum']].extend(syn)
            old_b, old_t = by_stratum_cost['finephrase_organic_parent']
            by_stratum_cost['finephrase_organic_parent'] = (old_b + nbytes // 2, old_t + dt / 2.0)
            ob, ot = by_stratum_cost[sp['stratum']]
            by_stratum_cost[sp['stratum']] = (ob + nbytes - nbytes // 2, ot + dt / 2.0)
        else:
            by_stratum_recs[sp['stratum']].extend(recs)
            ob, ot = by_stratum_cost[sp['stratum']]
            by_stratum_cost[sp['stratum']] = (ob + nbytes, ot + dt)
        print(f'  -> scanned={len(recs)}, mib={nbytes/(1024*1024):.2f}, sec={dt:.2f}', flush=True)

    # Save private JSONLs per stratum and run census + overlap analysis
    census_reports = {}
    stratum_fps: dict[str, set[str]] = {}
    stratum_exact: dict[str, set[str]] = {}
    for st_name, recs in sorted(by_stratum_recs.items()):
        p_out = norm_dir / f'{st_name}.jsonl'
        if not reacquire_only or st_name in reacquire_only or not p_out.exists():
            with p_out.open('w', encoding='utf-8') as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
        b_cnt, sec = by_stratum_cost[st_name]
        if reacquire_only and st_name not in reacquire_only and st_name in prior_strata:
            rep = prior_strata[st_name]
        else:
            rep = summarize_strata(
                recs,
                seed=seed,
                limit=limit,
                encode=encode,
                tokenizer_sha256=tokenizer_sha256,
                acquisition_bytes=b_cnt,
                elapsed_seconds=sec,
            )
        census_reports[st_name] = rep
        # Fingerprint up to 2,000 scanned valid texts for cross-source overlap check
        fps = set()
        ex_set = set()
        for r in recs[:2000]:
            t = r.get('text') or ''
            if isinstance(t, str) and len(t) >= 120:
                fps |= doc_window_keys(t)
                ex_set.add(hashlib.sha256(' '.join(words(t)).encode()).hexdigest())
        stratum_fps[st_name] = fps
        stratum_exact[st_name] = ex_set

    # Compute cross-stratum exact and 16-word minimizer overlap pairs (>0 hits)
    overlap_pairs = []
    names = sorted(stratum_fps)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ex_shared = len(stratum_exact[a] & stratum_exact[b])
            fp_shared = len(stratum_fps[a] & stratum_fps[b])
            if ex_shared or fp_shared >= 5:
                overlap_pairs.append({
                    'stratum_a': a,
                    'stratum_b': b,
                    'exact_doc_matches': ex_shared,
                    'shared_16word_minimizers': fp_shared,
                })

    # Record unavailable/quarantined upstream sources
    quarantined_upstream = []
    for s in inv['sources']:
        src = s['source']
        if src in (
            'nvidia/Nemotron-CC-Code-v1',
            'nvidia/Nemotron-CC-Math-v1',
            'nvidia/Nemotron-Pretraining-Code-v1',
            'nvidia/Nemotron-CC-v2',
            'bigcode/the-stack-v2',
        ):
            quarantined_upstream.append({
                'source': src,
                'revision': s['revision'],
                'lane': s['lane'],
                'priority': s['priority'],
                'gated': s['gated'],
                'http_status': 403,
                'shard_count': s['shard_count'],
                'shard_bytes': s['shard_bytes'],
                'custody': 'quarantine',
                'reason': f"gated_{s['gated']}_unauthorized",
                'admitted_positions': 0,
            })
        elif src == 'HuggingFaceTB/stack-edu':
            quarantined_upstream.append({
                'source': src,
                'revision': s['revision'],
                'lane': s['lane'],
                'priority': s['priority'],
                'gated': False,
                'shard_count': s['shard_count'],
                'shard_bytes': s['shard_bytes'],
                'custody': 'quarantine',
                'reason': 'metadata_only_swh_blob_id_no_source_bytes',
                'admitted_positions': 0,
            })

    summary = {
        'schema': 'datagoblin.pretrain.sieve.census-summary.v1',
        'seed': seed,
        'tokenizer_sha256': tokenizer_sha256,
        'admitted_positions': 0,
        'quarantined_upstream_sources': quarantined_upstream,
        'strata': census_reports,
        'cross_stratum_overlaps': overlap_pairs,
    }
    (out_dir / 'source_census_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print('Wrote source_census_summary.json successfully.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--private-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--seed', default='neon-sieve-01a-20261208')
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--tokenizer-sha256', required=True)
    ap.add_argument('--holdout', type=Path, required=True)
    ap.add_argument('--token-file', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=2000)
    ap.add_argument('--reacquire-only', nargs='*', default=None)
    args = ap.parse_args()
    tok = args.token_file.read_text(encoding='utf-8').strip()
    run_all(
        private_dir=args.private_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        tokenizer_path=args.tokenizer,
        tokenizer_sha256=args.tokenizer_sha256,
        holdout_path=args.holdout,
        hf_token=tok,
        limit=args.limit,
        reacquire_only=set(args.reacquire_only) if args.reacquire_only else None,
    )


if __name__ == '__main__':
    main()
