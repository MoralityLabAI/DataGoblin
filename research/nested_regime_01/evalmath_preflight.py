"""EvalMath: plan independent-world evaluation resolution before spending compute.

Pure standard library. Pilot must come from development worlds. The output is
planning advice, never a p-value or confirmation of a mechanistic hypothesis.
"""
from __future__ import annotations
import argparse, json, math
from fractions import Fraction as F
from math import comb
from statistics import NormalDist, stdev
from pathlib import Path


def fraction(v, key, signed=False):
    if isinstance(v, bool) or not isinstance(v, (str,int,F)):
        raise ValueError(f'{key}: use rational/decimal strings')
    x=F(v)
    if not (-1 if signed else 0)<=x<=1:raise ValueError(f'{key}: outside range')
    return x


def upper_quantile(shams, q=F(95,100), confidence=F(95,100)):
    """Smallest order statistic with >=confidence coverage of population q-quantile.

    Requires independent sham worlds, one worst-case sham magnitude per world.
    An upper tolerance bound can fail to exist for small world counts.
    """
    n=len(shams)
    for k in range(1,n+1):
        cdf=sum((F(comb(n,j))*q**j*(1-q)**(n-j) for j in range(k)),F(0))
        if cdf>=confidence:return sorted(shams)[k-1],k
    return None,None


def compute_allocation(spec, reasons, minimum_sign_roots):
    """Recommend development work; never change the legacy confirmation gate."""
    diagnostics=spec.get('allocation_diagnostics',{})
    allowed={'invalid_splits','delivery_failed','fit_seed_variance_dominates'}
    if not isinstance(diagnostics,dict) or diagnostics.keys()-allowed-{'evidence_ref'}:
        raise ValueError('invalid allocation_diagnostics')
    if any(type(diagnostics[key]) is not bool for key in diagnostics.keys() & allowed):
        raise ValueError('allocation diagnostic flags must be boolean')
    evidence=diagnostics.get('evidence_ref')
    if (('evidence_ref' in diagnostics or any(diagnostics.get(key) for key in allowed))
        and (not isinstance(evidence,str) or not evidence.strip())):
        raise ValueError('allocation_diagnostics.evidence_ref required')

    if diagnostics.get('invalid_splits'):
        return 'RESAMPLE_SPLITS','audited_split_invalid'
    unverified={'development_pilot_unverified','heldout_unsealed','independence_unverified'}
    if unverified.intersection(reasons):
        return None,'audit_split_and_root_provenance'
    if diagnostics.get('delivery_failed'):
        return 'REDESIGN_INTERVENTION','audited_delivery_failure'
    # A calibrated floor or known scientific/measurement floor can rule out
    # scaling the same intervention. A split audit takes precedence.
    weak={'target_below_mechanistic_variation_floor',
          'pilot_effect_not_above_mechanistic_variation_floor',
          'zero_variance_pilot_power_uninformative'}
    if weak.intersection(reasons):
        return 'REDESIGN_INTERVENTION','effect_not_resolvable'
    # Fit seeds cannot resolve missing sham calibration or independent worlds.
    root_calibration={'sham_quantile_uncalibrated','too_few_pilot_worlds'}
    if root_calibration.intersection(reasons):
        return 'ADD_FRESH_ROOTS','independent_development_calibration_needed'
    if spec['confirm_units_planned']<minimum_sign_roots:
        return 'ADD_FRESH_ROOTS','exact_sign_test_root_minimum'
    if diagnostics.get('fit_seed_variance_dominates'):
        return 'ADD_FIT_SEEDS','audited_fit_seed_variance'
    if 'confirmation_underpowered' in reasons:
        return 'ADD_FRESH_ROOTS','independent_confirmation_roots_needed'
    if not reasons:
        return 'READY_FOR_CONFIRMATION','statistical_gate_passed_review_protocol'
    return None,'unclassified_planning_blocker'


def reporting_fields(spec, reasons, observed_mean, variation, minimum_sign_roots):
    """Claim-local reporting advice. The original statistical gate is unchanged."""
    blockers=set(reasons)
    diagnostics=spec.get('allocation_diagnostics',{})
    observation=('NO_POSITIVE_PILOT_SIGNAL' if observed_mean<=0 else
                 'PILOT_EFFECT_BELOW_FLOOR' if observed_mean<=variation else
                 'PILOT_SIGNAL_ABOVE_FLOOR')
    if diagnostics.get('invalid_splits'):
        verdict,action='RESAMPLE_SPLITS','Freeze a fresh disjoint split; retain the invalid receipt.'
    elif blockers & {'development_pilot_unverified','independence_unverified'}:
        if (spec.get('pilot_from_development_only') is False and spec.get('heldout_sealed') is True
            and 'independence_unverified' not in blockers):
            verdict,action='AUDIT_PROVENANCE','preflight.py is for pre-run development planning only. For a preregistered, zero-refit sealed confirmation cohort, run confirm.py; otherwise verify development-only origin before choosing compute.'
        else:
            verdict,action='AUDIT_PROVENANCE','Verify development-only origin and independent root groups before choosing compute.'
    elif diagnostics.get('delivery_failed'):
        verdict,action='REPAIR_INTERVENTION_DELIVERY','Verify delivered dose against a matched control before repeating the intervention.'
    elif observation=='NO_POSITIVE_PILOT_SIGNAL':
        verdict,action=observation,'Preserve the directional pilot; stop scaling this contrast unless a new mechanism or instrument motivates a new test.'
    elif 'target_below_mechanistic_variation_floor' in blockers:
        verdict,action='TARGET_BELOW_EFFECT_FLOOR','Choose a scientifically justified resolvable contrast or improve the measurement instrument.'
    elif observation=='PILOT_EFFECT_BELOW_FLOOR':
        verdict,action=observation,'Preserve the measured effect; test a stronger contrast or improve delivery before adding confirmation roots.'
    elif 'sham_quantile_uncalibrated' in blockers:
        verdict,action='CALIBRATE_SHAMS','Acquire independent matched sham worlds or an audited external tolerance bound.'
    elif 'too_few_pilot_worlds' in blockers or spec['confirm_units_planned']<minimum_sign_roots:
        verdict,action='ADD_FRESH_ROOTS','Acquire independent development or planned confirmation roots for the reported root-count deficit.'
    elif diagnostics.get('fit_seed_variance_dominates'):
        verdict,action='ADD_FIT_SEEDS','Repeat root-preserving fits under the audited seed-variance diagnosis; do not count fits as roots.'
    elif 'confirmation_underpowered' in blockers:
        verdict,action='ADD_FRESH_ROOTS','Plan enough independent confirmation roots to resolve the declared effect; freeze before readout.'
    elif 'heldout_unsealed' in blockers:
        verdict,action='SEAL_FRESH_CONFIRMATION','Freeze a new disjoint confirmation population and protocol before any readout.'
    elif not blockers:
        verdict,action='READY_FOR_CONFIRMATION','Review the frozen protocol and independent authorization before opening any confirmation data.'
    else:
        verdict,action='AUDIT_UNCLASSIFIED_BLOCKER','Resolve the recorded blockers before allocating compute.'
    return dict(verdict=verdict, next_action=action, pilot_observation=observation,
                statistical_gate='BLOCKED' if blockers else 'READY_FOR_REVIEW',
                confirmation_authorized=False)


def report_view(result):
    """Versioned human-facing JSON; old machine consumers retain the v1 contract."""
    out=dict(result)
    out.pop('decision')
    out['schema']='EvalMath/mechinterp-power-report/v2'
    return out


def preflight(spec):
    if spec.get('schema_version')!=1:raise ValueError('schema_version must be 1')
    for field in ('experiment_id','independent_unit'):
        if not isinstance(spec.get(field),str) or not spec[field].strip():raise ValueError(f'{field} required')
    alpha=fraction(spec.get('alpha'),'alpha')
    min_effect=fraction(spec.get('scientific_min_effect'),'scientific_min_effect')
    target=fraction(spec.get('target_effect'),'target_effect')
    resolution=fraction(spec.get('measurement_resolution'),'measurement_resolution')
    quantile=fraction(spec.get('sham_quantile'),'sham_quantile')
    confidence=fraction(spec.get('sham_confidence'),'sham_confidence')
    if not 0<alpha<1 or not 0<quantile<1 or not 0<confidence<1:raise ValueError('invalid probability')
    m,g=spec.get('planned_comparisons'),spec.get('confirm_units_planned')
    if type(m)!=int or m<1 or type(g)!=int or g<2:raise ValueError('invalid comparisons or confirmation units')
    rows=spec.get('pilot')
    if not isinstance(rows,list) or not rows:raise ValueError('pilot worlds required')
    ids=set();effects=[];shams=[]
    for row in rows:
        rid=row.get('unit_id')
        if not isinstance(rid,str) or not rid or rid in ids:raise ValueError('unique pilot unit_id required')
        ids.add(rid)
        effects.append(fraction(row.get('paired_effect'),'paired_effect',True))
        null=row.get('sham_effects')
        if not isinstance(null,list) or not null:raise ValueError('matched shams required per independent world')
        shams.append(max(abs(fraction(z,'sham',True)) for z in null))
    floor,rank=upper_quantile(shams,quantile,confidence)
    external=spec.get('external_sham_floor')
    if external is not None:
        if not isinstance(spec.get('external_sham_source'),str) or not spec['external_sham_source'].strip():
            raise ValueError('external_sham_source required')
        floor=max(floor or F(0),fraction(external,'external_sham_floor'))
    variation=max(min_effect,resolution,floor or F(0))
    observed_mean=sum(effects,F(0))/len(effects)
    sigma=stdev(map(float,effects)) if len(effects)>=2 else None
    delta=float(target-variation)
    z=NormalDist().inv_cdf(1-float(alpha)/(2*m))+NormalDist().inv_cdf(.80)
    # Even an ideal, all-positive exact sign test cannot clear a one-sided
    # Bonferroni family with fewer than this many independent model roots.
    min_sign_roots=0
    while m*F(1,2)**min_sign_roots>alpha:
        min_sign_roots+=1
    # A zero-variance null development pilot contains no information for
    # extrapolating a positive, hypothetical target's normal-approximation
    # variance. Do not turn that zero into a 2-root power claim.
    pilot_variance_uninformative=(sigma==0 and observed_mean<=variation)
    required=(max(min_sign_roots,2,math.ceil((z*sigma/delta)**2))
              if sigma is not None and delta>0 and not pilot_variance_uninformative else None)
    mde=(float(variation)+z*sigma/math.sqrt(g)
         if sigma is not None and not pilot_variance_uninformative else None)
    reasons=[]
    if not spec.get('pilot_from_development_only') is True:reasons.append('development_pilot_unverified')
    if not spec.get('heldout_sealed') is True:reasons.append('heldout_unsealed')
    if not spec.get('units_independent') is True:reasons.append('independence_unverified')
    if floor is None:reasons.append('sham_quantile_uncalibrated')
    if len(effects)<8:reasons.append('too_few_pilot_worlds')
    if delta<=0:reasons.append('target_below_mechanistic_variation_floor')
    if observed_mean<=variation:
        reasons.append('pilot_effect_not_above_mechanistic_variation_floor')
    if pilot_variance_uninformative:
        reasons.append('zero_variance_pilot_power_uninformative')
    if required is None or required>g:reasons.append('confirmation_underpowered')
    allocation,allocation_reason=compute_allocation(spec,reasons,min_sign_roots)
    return {'schema':'EvalMath/mechinterp-power-preflight/v1','evaluation_phase':'pre_run_planning',
        'experiment_id':spec['experiment_id'],
        'decision':'REDESIGN_OR_PILOT_ONLY' if reasons else 'READY_FOR_CONFIRMATION',
        **reporting_fields(spec,reasons,observed_mean,variation,min_sign_roots),
        'compute_allocation_verdict':allocation,'compute_allocation_reason':allocation_reason,
        'compute_allocation_evidence_ref':spec.get('allocation_diagnostics',{}).get('evidence_ref'),
        'reasons':reasons,'independent_unit':spec['independent_unit'],
        'pilot_worlds':len(effects),'planned_confirmation_worlds':g,
        'mean_pilot_effect':float(observed_mean),
        'pilot_world_sigma':sigma,'observed_worst_sham':float(max(shams)),
        'upper_sham_quantile':float(floor) if floor is not None else None,'order_statistic_rank':rank,
        'mechanistic_variation_floor':float(variation),'target_effect':float(target),
        'planned_comparisons':m,'minimum_exact_sign_test_roots':min_sign_roots,
        'approx_worlds_for_80pct_power':required,
        'approx_resolvable_effect':mde,
        'limits':'Pre-run development planning only (use confirm.py for preregistered, zero-refit post-run confirmation cohorts). Normal-based power uses target_effect minus mechanistic_variation_floor and is planning only; for 59 <= n <= 92 at q=0.95 and confidence=0.95, upper_sham_quantile equals the single sample maximum. A zero-effect zero-variance pilot cannot support extrapolating a hypothetical positive effect. Root and sham independence, symmetry, readout sealing, and the scientific effect floor require independent audits. Repeated outcomes within a root are never additional worlds.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--strict',action='store_true')
    p.add_argument('--report',action='store_true',help='human-facing v2 report without legacy decision')
    a=p.parse_args();result=preflight(json.loads(a.pilot.read_text()))
    s=json.dumps(report_view(result) if a.report else result,indent=2,sort_keys=True)+'\n'
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(s)
    else:print(s,end='')
    return 2 if a.strict and result['decision']!='READY_FOR_CONFIRMATION' else 0
if __name__=='__main__':raise SystemExit(main())
