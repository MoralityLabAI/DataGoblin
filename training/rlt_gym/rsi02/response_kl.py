"""Response-only KL for one completion scored in two different prompt contexts."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def response_kl(student_logits, teacher_logits, student_labels, teacher_labels, *,
                direction='forward', temperature=1.0):
    """Shift causal logits, align per-row response tokens, detach teacher; ignore index -100.

    The caller must use the same tokenizer and the very same sampled completion in both contexts.
    Labels must mask every prompt and padding token. Teacher and student can have different prompt lengths.
    Forward means KL(teacher || student); reverse means KL(student || teacher).
    """
    if direction not in ('forward', 'reverse') or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('invalid KL configuration')
    if (student_logits.ndim != 3 or teacher_logits.ndim != 3 or student_labels.ndim != 2
            or teacher_labels.ndim != 2 or student_logits.shape[:2] != student_labels.shape
            or teacher_logits.shape[:2] != teacher_labels.shape
            or student_logits.shape[0] != teacher_logits.shape[0]
            or student_logits.shape[-1] != teacher_logits.shape[-1]):
        raise ValueError('incompatible logits or labels')
    if student_labels.dtype != torch.long or teacher_labels.dtype != torch.long:
        raise ValueError('labels must be integer token IDs')
    if (student_labels[:, 0] != -100).any() or (teacher_labels[:, 0] != -100).any():
        raise ValueError('first position cannot carry a causal response label')
    s_rows, t_rows = [], []
    for s, t, sl, tl in zip(student_logits, teacher_logits, student_labels, teacher_labels, strict=True):
        sm, tm = sl[1:] != -100, tl[1:] != -100
        si, ti = sm.nonzero().flatten(), tm.nonzero().flatten()
        if (not len(si) or len(si) != len(ti) or int(si[-1] - si[0] + 1) != len(si)
                or int(ti[-1] - ti[0] + 1) != len(ti)
                or not torch.equal(sl[1:][sm].cpu(), tl[1:][tm].cpu())):
            raise ValueError('response alignment mismatch')
        if (sl[1:][sm] < 0).any() or (sl[1:][sm] >= s.shape[-1]).any():
            raise ValueError('response label outside vocabulary')
        s_rows.append(s[:-1][sm])
        t_rows.append(t[:-1][tm].detach().to(s.device))
    if not s_rows:
        raise ValueError('empty batch')
    log_s = F.log_softmax(torch.cat(s_rows).float() / temperature, dim=-1)
    log_t = F.log_softmax(torch.cat(t_rows).float() / temperature, dim=-1)
    if direction == 'forward':
        loss = (log_t.exp() * (log_t - log_s)).sum(-1).mean()
    else:
        loss = (log_s.exp() * (log_s - log_t)).sum(-1).mean()
    if not torch.isfinite(loss):
        raise ValueError('nonfinite KL')
    return loss * temperature**2
