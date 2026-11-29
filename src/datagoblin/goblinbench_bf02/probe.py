"""Tokenizer-checked legal-action probes, independent of model architecture.

Scores a finite one-token semantic codebook under the model's unmasked next
token distribution. Separately performs greedy free/finite-JSON-trie decode
with identical prompt and budget. Host never replaces a choice with gold.
"""
from __future__ import annotations

import math
import random
import time
from fractions import Fraction as F

from .codec import canon, digest, parse
from .corpus import actor_text

LETTERS=tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def ids(tok,text):
    return list(tok.encode(text,add_special_tokens=False).ids)


def suffix(tok,prompt,continuation):
    """Reject tokenizer boundary merges; do not score separately encoded strings."""
    prefix=ids(tok,prompt)
    whole=ids(tok,prompt+continuation)
    if not prefix or whole[:len(prefix)]!=prefix:
        return None
    return whole[len(prefix):]


def menu_prompt(public,mode,permutation):
    menu=[f"{LETTERS[i]} = {canon(public['actions'][j])}" for i,j in enumerate(permutation)]
    return actor_text(public,mode)+"\nOptions:\n"+"\n".join(menu)


def semantic_contract(tok,public,mode,perm):
    base=menu_prompt(public,mode,perm)+"\nChoose exactly one option letter."
    for ending in ("\nAnswer:\n","\nAnswer:"," \nChoice:\n"):
        prompt=base+ending
        for space in (""," "):
            continuations=[suffix(tok,prompt,space+LETTERS[i]) for i in range(len(perm))]
            if all(v is not None and len(v)==1 for v in continuations):
                tokens=[v[0] for v in continuations]
                if len(set(tokens)) == len(tokens) and all(
                    tok.decode([t], skip_special_tokens=False).strip() == LETTERS[i]
                    for i, t in enumerate(tokens)
                ):
                    return prompt,tokens
    raise ValueError("no boundary-safe one-token codebook for this tokenizer")


def permutation(public,index):
    rng=random.Random(int(digest([public["id"],"option_permutation",index])[:16],16))
    order=list(range(len(public["actions"])))
    rng.shuffle(order)
    return order


def logsumexp(xs):
    high=max(xs)
    return high+math.log(sum(math.exp(x-high) for x in xs))


def semantic_metrics(logits,tokens,perm,values):
    if not logits or not all(math.isfinite(v) for v in logits):
        raise ValueError("nonfinite logits")
    if any(not 0<=t<len(logits) for t in tokens):
        raise ValueError("token out of vocabulary")
    if len(set(tokens))!=len(tokens) or sorted(perm)!=list(range(len(values))) or len(tokens)!=len(perm):
        raise ValueError("menu mismatch")
    selected=[logits[t] for t in tokens]
    logz=logsumexp(selected)
    q=[F(v) for v in values]
    best=max(q)
    good=[i for i,j in enumerate(perm) if q[j]==best]
    bad=[i for i,j in enumerate(perm) if q[j]!=best]
    pick=max(range(len(tokens)),key=lambda i:(selected[i],-i))
    chosen=perm[pick]
    log_legal = logz - logsumexp(logits)
    log_optimal_given_legal = logsumexp([selected[i] for i in good]) - logz
    return {"chosen_index":chosen,"correct":q[chosen]==best,
            "regret":str(best-q[chosen]),
            "conditional_optimal_mass": math.exp(log_optimal_given_legal),
            "raw_legal_token_mass": math.exp(log_legal),
            "raw_optimal_token_mass": math.exp(log_legal + log_optimal_given_legal),
            "best_good_minus_best_bad_logit": (
                max(selected[i] for i in good) - max(selected[i] for i in bad) if bad else None
            ),
            "option_log_probs":[selected[i]-logz for i in range(len(perm))],
            "permutation":perm}


def json_contract(tok,public,mode,perm,eos):
    base=menu_prompt(public,mode,perm)+"\nReturn exactly the JSON object for your chosen action."
    for ending in ("\nAction:\n","\nAction:","\nJSON:\n"):
        prompt=base+ending
        # Both free and constrained decoders use this exact tokenized prompt.
        for space in (""," "):
            paths=[suffix(tok,prompt,space+canon(public["actions"][j])) for j in perm]
            if all(p and eos not in p for p in paths):
                table={(*p, eos):j for p,j in zip(paths,perm,strict=True)}
                if len(table)!=len(perm):
                    continue
                try:
                    exact = all(
                        canon(parse(tok.decode(list(seq[:-1]), skip_special_tokens=False).strip()))
                        == canon(public["actions"][j])
                        for seq, j in table.items()
                    )
                except (ValueError,TypeError):
                    exact=False
                if exact:
                    return prompt,table
    raise ValueError("no boundary-safe action JSON paths")


def greedy(scorer,prefix,max_new,eos,*,paths=None):
    """Finite trie restriction: only logits pick branches.

    All legal JSON paths must fit. If not, report budget infeasibility
    rather than silently pruning the better action. Free mode has no mask.
    """
    if paths is not None and max(map(len,paths))>max_new:
        return {"status":"menu_exceeds_output_budget","tokens":[],"work":0,"chosen_index":None}
    state,logits=scorer.prefill(prefix)
    generated=[]
    chosen=None
    work=len(prefix)
    for _ in range(max_new):
        if not logits or not all(math.isfinite(x) for x in logits):
            raise ValueError("nonfinite decoding logits")
        allowed=range(len(logits)) if paths is None else sorted({
            seq[len(generated)] for seq in paths
            if len(seq)>len(generated) and seq[:len(generated)]==tuple(generated)})
        if not allowed:
            raise AssertionError("trie has no continuation")
        token=max(allowed,key=lambda i:(logits[i],-i))
        generated.append(token)
        if token==eos:
            if paths is not None:
                chosen=paths[tuple(generated)]
            return {"status":"eos","tokens":generated,"work":work,"chosen_index":chosen}
        if len(generated)<max_new:
            state,logits=scorer.advance(state,token)
            work+=1
    return {"status":"length","tokens":generated,"work":work,"chosen_index":chosen}


def grade_json(tok,result,public,gold,eos,*,paths=None):
    generated=result["tokens"]
    content=generated[:-1] if generated and generated[-1]==eos else generated
    text=tok.decode(content,skip_special_tokens=False)
    index=None
    try:
        obj=parse(text.strip())
        if isinstance(obj,dict):
            index=next((i for i,a in enumerate(public["actions"]) if canon(a)==canon(obj)),None)
    except (ValueError,TypeError):
        pass
    if paths is not None and result["status"]=="eos" and index!=result["chosen_index"]:
        raise AssertionError("decoded trie path changed action")
    q=[F(v) for v in gold["q"]]
    return {**result,"raw_text":text,"decoded_index":index,"valid_action":index is not None,
            "eos_terminated": bool(generated and generated[-1] == eos),
            "correct":index is not None and q[index]==max(q),
            "regret":str(max(q)-q[index]) if index is not None else None}


def decode_budget(paths, prompt_tokens, output_budget, context):
    """Eligibility is shared across arms and independent of logits and gold."""
    minimum = max(map(len, paths))  # Paths include EOS.
    return {
        "menu_required_output_tokens": minimum,
        "matched_feasible": minimum <= output_budget and prompt_tokens + output_budget <= context,
    }


def decode_metrics(rows):
    """Keep operational scores separate from the common feasible subset."""
    feasible = [row for row in rows if row["matched_feasible"]]

    def rate(panel, field):
        return sum(bool(row.get(field)) for row in panel) / len(panel) if panel else None

    return {
        "matched_feasible_count": len(feasible),
        "matched_feasible_correct": rate(feasible, "correct"),
        "valid_action_all": rate(rows, "valid_action"),
        "eos_terminated_all": rate(rows, "eos_terminated"),
        "valid_action_matched_feasible": rate(feasible, "valid_action"),
        "eos_terminated_matched_feasible": rate(feasible, "eos_terminated"),
    }


def probe(scorer,tok,public,gold,mode,perm_index,*,context=2048,max_new=128,eos=0,decode=False):
    if public["id"]!=gold["id"] or len(public["actions"])!=len(gold["q"]):
        raise ValueError("public/gold join")
    perm=permutation(public,perm_index)
    prompt,tokens=semantic_contract(tok,public,mode,perm)
    prefix=ids(tok,prompt)
    result={"id":public["id"],"family":public["family"],"mode":mode,"perm_index":perm_index,
            "prompt_tokens":len(prefix)}
    if len(prefix)+1>context:
        result["status"]="context_overflow"
        return result
    t0=time.perf_counter()
    _,logits=scorer.prefill(prefix)
    result.update(semantic_metrics(logits,tokens,perm,gold["q"]))
    result["status"]="scored"
    result["semantic_wall_seconds"]=time.perf_counter()-t0
    result["semantic_token_positions"]=len(prefix)
    if decode:
        jp,paths=json_contract(tok,public,mode,perm,eos)
        ji=ids(tok,jp)
        result["json_prompt_tokens"]=len(ji)
        result.update(decode_budget(paths, len(ji), max_new, context))
        if len(ji)+max_new>context:
            result["json_status"]="context_overflow"
            return result
        for label,restriction in (("free",None),("trie",paths)):
            t0=time.perf_counter()
            r=greedy(scorer,ji,max_new,eos,paths=restriction)
            result[label]=grade_json(tok,r,public,gold,eos,paths=restriction)
            result[label]["wall_seconds"]=time.perf_counter()-t0
    return result
