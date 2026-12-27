#!/usr/bin/env python3
"""Phase C Stage 2 — Narrative-Only Extraction (Zero-Oracle Strict Indexed Binder & Learned Neural Extractor).

Implements two completely distinct narrative-only extraction pipelines reading ONLY raw theatrical
prose passages (`chronicle` and 2-hop alias `protocol` genres) with ZERO access to compiled symbolic
ground truth or solver hints:
  1. `StrictIndexedNarrativeExtractor`: Deterministic zero-oracle `[S1]..[Sk]` evidence-binding
     extractor extending BLC-24's discipline (indexed sentence citations, mandatory two-hop cue-alias
     linkage, authority/quorum validation, explicit abstention on ambiguity/incomplete evidence).
  2. `NeuralNarrativeExtractor`: Learned Transformer text-to-board extractor trained STRICTLY on
     `(narrative_text -> 192-cell board)` pairs from the `train` split ONLY (train-only vocabulary,
     zero dev/sealed_confirm access). Exposes how realistic neural extraction noise propagates into
     ALL 5 downstream arms (EBR Native, Recurrent Transformer, EBR Ablated, EBR+Progress, Exact Solver),
     charging full extraction FLOPs & wall-clock latency honestly!
"""
from __future__ import annotations

import re
import time
from typing import Any

import numpy as np
import torch
from stagecraft_benchmark import (
    BOARD_SEQ_LEN,
    EBR_REPRO_CHOICES,
    EBR_REPRO_SPOOLS,
    MAX_OBLIGATIONS,
    NUM_CHOICES,
    VOCAB_SIZE,
    Obligation,
    SceneOption,
    StagecraftSpec,
    decode_board_to_spec,
    encode_spec_to_board,
)
from torch import nn

CHOICE_TO_IDX = {name: i for i, name in enumerate(EBR_REPRO_CHOICES)}
SPOOL_TO_IDX = {name: i for i, name in enumerate(EBR_REPRO_SPOOLS)}


# ---------------------------------------------------------------------------
# Extractor 1: Zero-Oracle Strict Indexed Evidence-Binding Extractor
# ---------------------------------------------------------------------------
def extract_board_strict_indexed(passage: str, *, world_id: str = "extracted") -> dict[str, Any]:
    """Zero-oracle strict `[S1]..[Sk]` indexed narrative-to-symbolic extractor with evidence receipts.

    Charges wall-clock extraction latency honestly and abstains cleanly if any required sentence
    or two-hop alias linkage is missing/ambiguous.
    """
    t0 = time.perf_counter()
    # Parse indexed sentences [S1] ...
    sent_map: dict[str, str] = {}
    for line in passage.splitlines():
        m = re.match(r"^\[(S\d+)\]\s+(.*)$", line.strip())
        if m:
            sent_map[m.group(1)] = m.group(2).strip()

    citations: list[dict[str, str]] = []
    errors: list[str] = []

    G, T = 0, 0
    is_protocol = False
    for sid, txt in sent_map.items():
        m_ch = re.match(r"^BACKSTAGE CHRONICLE DISPATCH:.*spans (\d+) scenes across (\d+) acts", txt)
        if m_ch:
            G, T = int(m_ch.group(1)), int(m_ch.group(2))
            citations.append({"field": "header", "sid": sid})
            break
        m_pr = re.match(
            r"^STAGE MANAGER RIGGING PROTOCOL:.*comprises (\d+) sequential acts totaling (\d+) encounters",
            txt,
        )
        if m_pr:
            T, G = int(m_pr.group(1)), int(m_pr.group(2))
            is_protocol = True
            citations.append({"field": "header", "sid": sid})
            break

    if G not in (6, 8, 10) or T not in (3, 4, 5):
        return {
            "extracted": False,
            "abstained": True,
            "errors": ["missing_or_invalid_header"],
            "board": None,
            "spec": None,
            "citations": citations,
            "extraction_ms": (time.perf_counter() - t0) * 1000.0,
            "extraction_flops": 0.0,
        }

    # Parse terminal climax goals
    goal_req: tuple[int, ...] = ()
    goal_forb: tuple[int, ...] = ()
    for sid, txt in sent_map.items():
        m_g = re.search(r"required active are \[(.*?)\];.*strictly forbidden are \[(.*?)\]", txt)
        if not m_g:
            m_g = re.search(r"Must achieve spools \[(.*?)\] while avoiding spools \[(.*?)\]", txt)
        if m_g:
            r_raw, f_raw = m_g.group(1).strip(), m_g.group(2).strip()
            goal_req = tuple(sorted(SPOOL_TO_IDX[x.strip()] for x in r_raw.split(",") if x.strip() in SPOOL_TO_IDX))
            goal_forb = tuple(sorted(SPOOL_TO_IDX[x.strip()] for x in f_raw.split(",") if x.strip() in SPOOL_TO_IDX))
            citations.append({"field": "terminal_goal", "sid": sid})
            break

    # Parse scenes / encounters
    scene_acts = [-1] * G
    scene_opts: list[tuple[SceneOption, ...] | None] = [None] * G
    for sid, txt in sent_map.items():
        m_sc = re.match(r"^SCENE (\d+) \(Act (\d+)\): (.*)\.$", txt)
        if m_sc:
            g_idx, act_idx, body = int(m_sc.group(1)) - 1, int(m_sc.group(2)) - 1, m_sc.group(3)
            scene_acts[g_idx] = act_idx
            opts = []
            for part in [p.strip() for p in body.split(";")]:
                m_bar = re.match(r"^(\w+) is barred locally$", part)
                if m_bar:
                    opts.append(SceneOption(legal=False, req_spool=-1, forb_spool=-1, emit_spool=-1))
                    continue
                m_ok = re.match(r"^(\w+) \((.*)\)$", part)
                if not m_ok:
                    errors.append(f"bad_scene_opt:{sid}")
                    continue
                det = m_ok.group(2)
                req_sp = forb_sp = emit_sp = -1
                mr = re.search(r"requires (\w+)", det)
                mf = re.search(r"forbids (\w+)", det)
                me = re.search(r"emits (\w+)", det)
                if mr and mr.group(1) in SPOOL_TO_IDX:
                    req_sp = SPOOL_TO_IDX[mr.group(1)]
                if mf and mf.group(1) in SPOOL_TO_IDX:
                    forb_sp = SPOOL_TO_IDX[mf.group(1)]
                if me and me.group(1) in SPOOL_TO_IDX:
                    emit_sp = SPOOL_TO_IDX[me.group(1)]
                opts.append(SceneOption(legal=True, req_spool=req_sp, forb_spool=forb_sp, emit_spool=emit_sp))
            if len(opts) == NUM_CHOICES:
                scene_opts[g_idx] = tuple(opts)
                citations.append({"field": f"scene_{g_idx}", "sid": sid})
            continue

        m_en = re.match(r"^ENCOUNTER (\d+) \[Act (\d+)\]: (.*)\.$", txt)
        if m_en:
            g_idx, act_idx, body = int(m_en.group(1)) - 1, int(m_en.group(2)) - 1, m_en.group(3)
            scene_acts[g_idx] = act_idx
            opts = []
            for part in [p.strip() for p in body.split("|")]:
                if re.match(r"^variant (\w+) is closed$", part):
                    opts.append(SceneOption(legal=False, req_spool=-1, forb_spool=-1, emit_spool=-1))
                    continue
                m_ok = re.match(r"^variant (\w+) \[(.*)\]$", part)
                if not m_ok:
                    errors.append(f"bad_enc_opt:{sid}")
                    continue
                det = m_ok.group(2)
                req_sp = forb_sp = emit_sp = -1
                mr = re.search(r"needs spool (\w+)", det)
                mf = re.search(r"blocked by spool (\w+)", det)
                me = re.search(r"triggers spool (\w+)", det)
                if mr and mr.group(1) in SPOOL_TO_IDX:
                    req_sp = SPOOL_TO_IDX[mr.group(1)]
                if mf and mf.group(1) in SPOOL_TO_IDX:
                    forb_sp = SPOOL_TO_IDX[mf.group(1)]
                if me and me.group(1) in SPOOL_TO_IDX:
                    emit_sp = SPOOL_TO_IDX[me.group(1)]
                opts.append(SceneOption(legal=True, req_spool=req_sp, forb_spool=forb_sp, emit_spool=emit_sp))
            if len(opts) == NUM_CHOICES:
                scene_opts[g_idx] = tuple(opts)
                citations.append({"field": f"scene_{g_idx}", "sid": sid})

    def _parse_clause(clause: str) -> tuple[int, int, str, int, int] | None:
        m1 = re.search(r"staging (\w+) in Scene (\d+) prohibits staging (\w+) in Scene (\d+)", clause)
        if m1:
            return (
                int(m1.group(2)) - 1,
                int(m1.group(4)) - 1,
                "forbid_pair",
                CHOICE_TO_IDX[m1.group(1)],
                CHOICE_TO_IDX[m1.group(3)],
            )
        m2 = re.search(r"staging (\w+) in Scene (\d+) mandates staging (\w+) in Scene (\d+)", clause)
        if m2:
            return (
                int(m2.group(2)) - 1,
                int(m2.group(4)) - 1,
                "imply_pair",
                CHOICE_TO_IDX[m2.group(1)],
                CHOICE_TO_IDX[m2.group(3)],
            )
        m3 = re.search(r"Scene (\d+) and Scene (\d+) must pick distinct staging variants", clause)
        if m3:
            return int(m3.group(1)) - 1, int(m3.group(2)) - 1, "neq_choice", 0, 0
        m4 = re.search(r"assigning variant (\w+) to Encounter (\d+) bars variant (\w+) at Encounter (\d+)", clause)
        if m4:
            return (
                int(m4.group(2)) - 1,
                int(m4.group(4)) - 1,
                "forbid_pair",
                CHOICE_TO_IDX[m4.group(1)],
                CHOICE_TO_IDX[m4.group(3)],
            )
        m5 = re.search(r"assigning variant (\w+) to Encounter (\d+) compels variant (\w+) at Encounter (\d+)", clause)
        if m5:
            return (
                int(m5.group(2)) - 1,
                int(m5.group(4)) - 1,
                "imply_pair",
                CHOICE_TO_IDX[m5.group(1)],
                CHOICE_TO_IDX[m5.group(3)],
            )
        m6 = re.search(r"Encounter (\d+) cannot repeat the variant staged at Encounter (\d+)", clause)
        if m6:
            return int(m6.group(1)) - 1, int(m6.group(2)) - 1, "neq_choice", 0, 0
        return None

    obligations: list[Obligation] = []
    if not is_protocol:
        # Parse authority roster first (sovereign vs suspended)
        sovereign = None
        for sid, txt in sent_map.items():
            ma = re.match(r"^AUTHORITY ROSTER: Only (.*?) holds lawful power.*; (.*?) is suspended", txt)
            if ma:
                sovereign = ma.group(1).strip()
                citations.append({"field": "authority_roster", "sid": sid})
                break
        for sid, txt in sent_map.items():
            mo = re.match(r"^OBLIGATION #(\d+): Morning ledger logged that (.*?); (.*)$", txt)
            if not mo:
                continue
            parsed = _parse_clause(mo.group(2))
            disp = mo.group(3)
            if parsed is None:
                errors.append(f"bad_obl_clause:{sid}")
                continue
            if sovereign and f"{sovereign} kept it BINDING" in disp:
                is_bind = True
            elif sovereign and f"{sovereign} signed an authenticated repeal rendering it VOIDED" in disp:
                is_bind = False
            else:
                errors.append(f"ungrounded_disposition:{sid}")
                continue
            sg, tg, kind, oa, ob_v = parsed
            obligations.append(Obligation(src_g=sg, tgt_g=tg, kind=kind, opt_a=oa, opt_b=ob_v, binding=is_bind))
            citations.append({"field": f"obl_{len(obligations) - 1}", "sid": sid})
    else:
        # Mandatory two-hop alias linkage: STATUTE DEFINITION (alias) + QUORUM RULING (alias)
        w1 = w2 = None
        for sid, txt in sent_map.items():
            mq = re.match(r"^QUORUM CHARTER:.*BOTH (.*?) and (.*?);", txt)
            if mq:
                w1, w2 = mq.group(1).strip(), mq.group(2).strip()
                citations.append({"field": "quorum_charter", "sid": sid})
                break
        alias_defs: dict[str, tuple[str, tuple[int, int, str, int, int]]] = {}
        alias_order: list[str] = []
        alias_rulings: dict[str, tuple[str, bool]] = {}
        for sid, txt in sent_map.items():
            md = re.match(r"^STATUTE DEFINITION \((.*?)\): Under .*?, (.*)\.$", txt)
            if md:
                aname = md.group(1).strip()
                parsed = _parse_clause(md.group(2))
                if parsed is None:
                    errors.append(f"bad_statute_def:{sid}")
                else:
                    alias_defs[aname] = (sid, parsed)
                    alias_order.append(aname)
                continue
            mr = re.match(r"^QUORUM RULING \((.*?)\): (.*)$", txt)
            if mr:
                aname, body = mr.group(1).strip(), mr.group(2)
                if w1 and w2 and f"Both {w1} and {w2} jointly countersigned {aname}" in body and "BINDING" in body:
                    alias_rulings[aname] = (sid, True)
                elif w1 and w2 and f"Only {w1} initialed {aname} while {w2} declined" in body and "VOIDED" in body:
                    alias_rulings[aname] = (sid, False)
                else:
                    errors.append(f"ungrounded_quorum_ruling:{sid}")
        for aname in alias_order:
            if aname not in alias_rulings:
                errors.append(f"missing_two_hop_ruling:{aname}")
                continue
            def_sid, (sg, tg, kind, oa, ob_v) = alias_defs[aname]
            rul_sid, is_bind = alias_rulings[aname]
            obligations.append(Obligation(src_g=sg, tgt_g=tg, kind=kind, opt_a=oa, opt_b=ob_v, binding=is_bind))
            citations.append({"field": f"obl_{len(obligations) - 1}_def", "sid": def_sid})
            citations.append({"field": f"obl_{len(obligations) - 1}_ruling", "sid": rul_sid})

    if errors or any(o is None for o in scene_opts) or len(obligations) > MAX_OBLIGATIONS:
        return {
            "extracted": False,
            "abstained": True,
            "errors": errors or ["incomplete_scenes"],
            "board": None,
            "spec": None,
            "citations": citations,
            "extraction_ms": (time.perf_counter() - t0) * 1000.0,
            "extraction_flops": float(len(passage) * 8),
        }

    tier = f"D{1 if G == 6 else (2 if G == 8 else 3)}_G{G}_T{T}_K{NUM_CHOICES}"
    spec = StagecraftSpec(
        world_id=world_id,
        root_id=world_id,
        split="extracted",
        tier=tier,
        variant="extracted",
        seed=0,
        G=G,
        T=T,
        K=NUM_CHOICES,
        scene_acts=tuple(scene_acts),
        options=tuple(o for o in scene_opts if o is not None),
        goal_req_spools=goal_req,
        goal_forb_spools=goal_forb,
        obligations=tuple(obligations),
    )
    board = encode_spec_to_board(spec)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "extracted": True,
        "abstained": False,
        "errors": [],
        "board": board,
        "spec": spec,
        "citations": citations,
        "extraction_ms": elapsed_ms,
        # Honest CPU scalar op accounting for regex/evidence binding
        "extraction_flops": float(len(passage) * 16),
    }


# ---------------------------------------------------------------------------
# Extractor 2: Learned Neural Narrative-to-Symbolic Transformer (Train-Only!)
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|\[|\]|\(|\)|:|;|#|\||,|\.")


def tokenize_narrative(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


class NarrativeVocab:
    """Word/punctuation vocabulary built STRICTLY on the `train` split."""

    def __init__(self, tok2id: dict[str, int] | None = None) -> None:
        self.tok2id = tok2id if tok2id is not None else {"<PAD>": 0, "<UNK>": 1}

    @classmethod
    def fit(cls, passages: list[str], max_vocab: int = 1024) -> NarrativeVocab:
        counts: dict[str, int] = {}
        for p in passages:
            for tok in tokenize_narrative(p):
                counts[tok] = counts.get(tok, 0) + 1
        tok2id = {"<PAD>": 0, "<UNK>": 1}
        for tok, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: max_vocab - 2]:
            tok2id[tok] = len(tok2id)
        return cls(tok2id)

    def encode(self, passage: str, max_len: int = 512) -> np.ndarray:
        toks = tokenize_narrative(passage)[:max_len]
        arr = np.zeros(max_len, dtype=np.int64)
        for i, t in enumerate(toks):
            arr[i] = self.tok2id.get(t, 1)
        return arr


class NeuralNarrativeExtractor(nn.Module):
    """Compact Transformer Encoder + Cross-Attention Board Query Decoder: raw narrative text -> [192] board tokens.

    Trained strictly on `(narrative, compiled_board)` pairs from `train` ONLY (zero dev/sealed_confirm access).
    """

    def __init__(
        self,
        text_vocab_size: int,
        max_text_len: int = 512,
        d_model: int = 192,
        n_heads: int = 4,
        n_enc_layers: int = 3,
        n_dec_layers: int = 2,
    ) -> None:
        super().__init__()
        self.text_vocab_size = text_vocab_size
        self.max_text_len = max_text_len
        self.d_model = d_model
        self.n_enc_layers = n_enc_layers
        self.n_dec_layers = n_dec_layers

        self.text_emb = nn.Embedding(text_vocab_size, d_model, padding_idx=0)
        self.text_pos = nn.Parameter(torch.randn(1, max_text_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_enc_layers)

        self.board_queries = nn.Parameter(torch.randn(1, BOARD_SEQ_LEN, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_dec_layers)
        self.head = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, text_ids: torch.Tensor) -> torch.Tensor:
        pad_mask = text_ids == 0
        h = self.text_emb(text_ids) + self.text_pos[:, : text_ids.shape[1], :]
        mem = self.encoder(h, src_key_padding_mask=pad_mask)
        q = self.board_queries.expand(text_ids.shape[0], -1, -1)
        out = self.decoder(q, mem, memory_key_padding_mask=pad_mask)
        return self.head(out)  # [B, 192, 64]

    def inference_flops_per_passage(self, text_len: int = 512) -> float:
        D = float(self.d_model)
        L = float(text_len)
        S = float(BOARD_SEQ_LEN)
        enc_l = 2.0 * L * (4.0 * D * D + 8.0 * D * D) + 4.0 * L * L * D
        dec_l = 2.0 * S * (4.0 * D * D + 4.0 * D * D + 8.0 * D * D) + 4.0 * S * S * D + 4.0 * S * L * D
        return float(self.n_enc_layers * enc_l + self.n_dec_layers * dec_l + 2.0 * S * D * VOCAB_SIZE)


def try_decode_neural_board(
    board_192: np.ndarray, *, world_id: str = "neural_extracted"
) -> tuple[StagecraftSpec | None, str | None]:
    """Validate whether a neural extractor's predicted [192] board parses cleanly into a well-formed StagecraftSpec."""
    try:
        sp = decode_board_to_spec(board_192, world_id=world_id)
        if sp.G not in (6, 8, 10) or sp.T not in (3, 4, 5):
            return None, "invalid_G_or_T"
        if any(a < 0 or a >= sp.T for a in sp.scene_acts):
            return None, "invalid_scene_act"
        for ob in sp.obligations:
            if not (0 <= ob.src_g < sp.G and 0 <= ob.tgt_g < sp.G):
                return None, "invalid_obl_scene_idx"
            if not (0 <= ob.opt_a < NUM_CHOICES and 0 <= ob.opt_b < NUM_CHOICES):
                return None, "invalid_obl_opt"
        return sp, None
    except Exception as exc:
        return None, f"parse_error:{type(exc).__name__}"
